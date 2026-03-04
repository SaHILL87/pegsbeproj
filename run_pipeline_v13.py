"""
run_pipeline_v13.py — HPUGO-enhanced GOBoost Training Pipeline

Usage:
  python run_pipeline_v13.py --sub_function bp --epochs 200 --batch_size 32
  python run_pipeline_v13.py --sub_function bp --no-hierarchy   # ablation
  python run_pipeline_v13.py --sub_function bp --no-pu-reweight --no-adaptive  # pure MGFL baseline

Requires:
  - GOBoost/ folder with megraph, configs, data
  - Pre-processed DGL graphs at ../MyProjectData/DME{task}/
"""

import os
import sys
import csv
import time
import json
import argparse
import traceback
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import warnings

# Add GOBoost to path for importing its modules
GOBOOST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GOBoost")
sys.path.insert(0, GOBOOST_DIR)

# GOBoost imports
from NEWDGLDataSet import GoTermDataset, collate_fn
from megraph.args_utils import get_args_and_model
from megraph.layers import layer_factory, register_layers_args
from megraph.models import model_factory, register_models_args
from megraph.torch_utils import get_num_params, set_global_seed
from megraph.utils import register_logging_args, set_logger
from dgl.dataloading import GraphDataLoader

# Local imports
from model_v13 import create_hpugo_loss_v13, HPUGOLossV13

# Restore working directory (GOBoost's imports may change it)
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ═══════════════════════════════════════════════════════════════
#  Evaluation Functions
# ═══════════════════════════════════════════════════════════════

def compute_fmax(y_true, y_pred, n_thresholds=100):
    """
    Compute protein-centric Fmax (CAFA-style).
    
    Args:
        y_true: [N, K] numpy array, binary ground truth
        y_pred: [N, K] numpy array, predicted probabilities
    Returns:
        fmax, best_threshold
    """
    N = y_true.shape[0]
    best_f = 0.0
    best_t = 0.0
    
    for t_idx in range(1, n_thresholds):
        threshold = t_idx / n_thresholds
        preds_binary = (y_pred >= threshold).astype(int)
        
        tp = (preds_binary * y_true).sum(axis=1)
        fp = (preds_binary * (1 - y_true)).sum(axis=1)
        fn = ((1 - preds_binary) * y_true).sum(axis=1)
        
        denom_p = tp + fp
        precision_per = np.divide(tp, denom_p, out=np.zeros_like(tp), where=denom_p > 0)
        
        denom_r = tp + fn
        recall_per = np.divide(tp, denom_r, out=np.zeros_like(tp), where=denom_r > 0)
        
        # Only consider proteins with at least one positive label
        has_pos = y_true.sum(axis=1) > 0
        if has_pos.sum() == 0:
            continue
        
        avg_precision = precision_per[has_pos].mean()
        avg_recall = recall_per[has_pos].mean()
        
        if avg_precision + avg_recall > 0:
            f_score = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
            if f_score > best_f:
                best_f = f_score
                best_t = threshold
    
    return best_f, best_t


def compute_aupr(y_true, y_pred):
    """Compute function-centric AUPR (macro-average)."""
    from sklearn.metrics import average_precision_score
    # Only compute for terms that have at least one positive
    mask = y_true.sum(axis=0) > 0
    if mask.sum() == 0:
        return 0.0
    return average_precision_score(y_true[:, mask], y_pred[:, mask], average='macro')


# ═══════════════════════════════════════════════════════════════
#  Annotation Loading
# ═══════════════════════════════════════════════════════════════

def load_GO_annot(filename):
    """Load GO annotations (same as GOBoost)."""
    onts = ['mf', 'bp', 'cc']
    prot2annot = {}
    goterms = {ont: [] for ont in onts}
    gonames = {ont: [] for ont in onts}
    with open(filename, mode='r') as tsvfile:
        reader = csv.reader(tsvfile, delimiter='\t')
        next(reader, None)
        goterms[onts[0]] = next(reader)
        next(reader, None)
        gonames[onts[0]] = next(reader)
        next(reader, None)
        goterms[onts[1]] = next(reader)
        next(reader, None)
        gonames[onts[1]] = next(reader)
        next(reader, None)
        goterms[onts[2]] = next(reader)
        next(reader, None)
        gonames[onts[2]] = next(reader)
        next(reader, None)
        counts = {ont: np.zeros(len(goterms[ont]), dtype=float) for ont in onts}
        for row in reader:
            prot, prot_goterms = row[0], row[1:]
            prot2annot[prot] = {ont: [] for ont in onts}
            for i in range(3):
                goterm_indices = [goterms[onts[i]].index(goterm) 
                                  for goterm in prot_goterms[i].split(',') if goterm != '']
                prot2annot[prot][onts[i]] = np.zeros(len(goterms[onts[i]]))
                prot2annot[prot][onts[i]][goterm_indices] = 1.0
                counts[onts[i]][goterm_indices] += 1.0
    return prot2annot, goterms, gonames, counts


# ═══════════════════════════════════════════════════════════════
#  Main Training Function
# ═══════════════════════════════════════════════════════════════

def run_training(args, graph_layer, graph_model):
    """Main training loop."""
    
    task_name = args.sub_function  # 'mf', 'bp', or 'cc'
    train_part = args.train_part   # 'All', 'Head', or 'Tail'
    
    print(f"\n{'='*60}")
    print(f"  HPUGO v13 Training: {task_name.upper()} ({train_part})")
    print(f"{'='*60}")
    
    # ── Dataset ──
    print("\n[1/4] Loading datasets...")
    train_set = GoTermDataset(
        set_type="train", task=task_name, 
        AF2model=args.AF2model, Train_part=train_part
    )
    valid_set = GoTermDataset(
        set_type="val", task=task_name,
        AF2model=args.AF2model, Train_part=train_part
    )
    
    train_loader = GraphDataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, pin_memory=True, drop_last=False,
        num_workers=args.num_workers, prefetch_factor=2
    )
    val_loader = GraphDataLoader(
        valid_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, pin_memory=True, drop_last=False,
        num_workers=args.num_workers, prefetch_factor=2
    )
    
    output_dim = valid_set.y_true.shape[-1]
    print(f"  Train: {len(train_set)}, Val: {len(valid_set)}")
    print(f"  Output dim ({task_name}): {output_dim}")
    
    # ── Model ──
    print("\n[2/4] Creating model...")
    task = 'gpred'
    input_dims = [0, 512, 0]  # GOBoost default
    output_dims = [output_dim, 0, 0]
    pe_dim = 0
    
    if args.layer in ["gcn"]:
        input_dims[2] = 0
    
    def build_conv(**kwargs):
        return graph_layer.from_args(args, **kwargs)
    
    model = graph_model.from_args(
        args,
        input_dims=input_dims,
        output_dims=output_dims,
        pe_dim=pe_dim,
        task=task,
        embed_method={},
        build_conv=build_conv,
    )
    model = model.to(args.device)
    num_params = get_num_params(model)
    print(f"  Parameters: {num_params:,}")
    
    # ── Loss ──
    print("\n[3/4] Creating HPUGO loss...")
    
    # Load GO terms
    annot_path = os.path.join(GOBOOST_DIR, "data", "nrPDB-GO_2019.06.18_annot.tsv")
    _, goterms_dict, _, counts = load_GO_annot(annot_path)
    goterms_list = goterms_dict[task_name]
    
    # Distribution path
    if args.AF2model:
        dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain", 
                                  f"distribution_{task_name}_All.txt")
    else:
        dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain",
                                  f"distribution_{task_name}.txt")
    if train_part == "Head":
        dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain",
                                  f"distribution_Head_{task_name}.txt")
    elif train_part == "Tail":
        dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain",
                                  f"distribution_Tail_{task_name}.txt")

    # Check distribution file
    if not os.path.exists(dist_path):
        if args.AF2model:
            dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain",
                                      f"distribution_{task_name}_All.txt")
        else:
            dist_path = os.path.join(GOBOOST_DIR, "data", "DMETrain",
                                      f"distribution_{task_name}.txt")
    
    obo_path = os.path.join(GOBOOST_DIR, "data", "go-basic.obo")
    
    ablation_str = (
        f"Hier={'ON' if not args.no_hierarchy else 'OFF'}, "
        f"PU={'ON' if not args.no_pu_reweight else 'OFF'}, "
        f"Adpt={'ON' if not args.no_adaptive else 'OFF'}"
    )
    print(f"  Ablation: {ablation_str}")
    
    loss_fn = create_hpugo_loss_v13(
        n_terms=output_dim,
        distribution_path=dist_path,
        obo_path=obo_path,
        goterms=goterms_list,
        ontology=task_name,
        gamma_neg=args.co,
        mgfl_pow=args.pow,
        hierarchy_lambda=args.hierarchy_lambda,
        use_hierarchy=not args.no_hierarchy,
        use_pu_reweight=not args.no_pu_reweight,
        use_adaptive=not args.no_adaptive,
    ).to(args.device)
    
    # Also create a validation loss (GOBoost-style, on CPU)
    from GOBoost.Loss.TrainLossVal import train_create_loss as val_loss_factory
    val_loss_fn = val_loss_factory(gamma_neg=args.co, pow=args.pow)
    val_loss_fn.create_weight(dist_path)
    
    # ── Optimizer ──
    optimizer = torch.optim.Adam(
        params=model.parameters(),
        **args.optimizer,
    )
    
    # ── Output directory ──
    output_dir = Path(args.output_dir) / f"{train_part}-{task_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    
    # ── Resume ──
    start_epoch = 0
    best_val_fmax = 0.0
    best_epoch = -1
    
    resume_path = ckpt_dir / f"best_{task_name}_{train_part}.pt"
    if args.resume and resume_path.exists():
        print(f"\n  Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0)
        best_val_fmax = ckpt.get('best_fmax', 0.0)
        best_epoch = ckpt.get('best_epoch', -1)
        print(f"  Resumed from epoch {start_epoch}, best Fmax={best_val_fmax:.4f}")
    
    # ── Training Loop ──
    print(f"\n[4/4] Training: {args.epochs} epochs, lr={args.optimizer.get('lr', 1e-4)}")
    print(f"{'='*60}")
    
    y_true_val = valid_set.y_true.float()
    patience_counter = 0
    patience = args.patience
    history = []
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # ── Train ──
        model.train()
        model.perturbed = False
        model.set_perturbed(False)
        
        train_loss_sum = 0.0
        train_steps = 0
        
        pbar = tqdm(train_loader, desc=f"  E{epoch+1:3d}/{args.epochs} [train]",
                    leave=False, unit="batch")
        for idx_batch, batch in enumerate(pbar):
            graph, y_true = batch[0].to(args.device), batch[1].to(args.device)
            
            out1, out2 = model(graph)
            loss, stats = loss_fn(out1, out2, y_true)
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss_sum += loss.item()
            train_steps += 1
            
            if train_steps % 10 == 0:
                pbar.set_postfix(loss=f"{train_loss_sum/train_steps:.4f}")
        
        pbar.close()
        avg_train_loss = train_loss_sum / max(train_steps, 1)
        
        # ── Validate ──
        model.eval()
        y_pred_list = []
        val_loss_sum = 0.0
        
        with torch.no_grad():
            model.perturbed = False
            model.set_perturbed(False)
            for batch in val_loader:
                graph, y_true_batch = batch[0].to(args.device), batch[1].to(args.device)
                out1, out2 = model(graph)
                out = 0.5 * out1 + 0.5 * out2
                out = torch.sigmoid(out)
                y_pred_list.append(out.cpu())
            
            y_pred_all = torch.cat(y_pred_list, dim=0)
            
            # Validation loss
            vl = val_loss_fn(y_pred_all, y_true_val)
            val_loss_sum = vl.item()
        
        # ── Metrics ──
        y_true_np = y_true_val.numpy()
        y_pred_np = y_pred_all.numpy()
        
        fmax, best_thresh = compute_fmax(y_true_np, y_pred_np)
        
        epoch_time = time.time() - epoch_start
        
        # ── Logging ──
        log_msg = (
            f"  Epoch {epoch+1:3d}/{args.epochs} | "
            f"loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss_sum:.4f} | "
            f"val_fmax={fmax:.4f} | "
            f"time={epoch_time/60:.1f}m"
        )
        
        improved = False
        if fmax > best_val_fmax:
            best_val_fmax = fmax
            best_epoch = epoch + 1
            patience_counter = 0
            improved = True
            
            # Save best checkpoint
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch + 1,
                'best_fmax': best_val_fmax,
                'best_epoch': best_epoch,
                'args': vars(args),
            }, ckpt_dir / f"best_{task_name}_{train_part}.pt")
            
            log_msg += f" ★ NEW BEST"
        else:
            patience_counter += 1
        
        print(log_msg)
        
        # Save history
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': val_loss_sum,
            'val_fmax': fmax,
            'best_thresh': best_thresh,
            'improved': improved,
        })
        
        # Save latest checkpoint
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch + 1,
            'best_fmax': best_val_fmax,
            'best_epoch': best_epoch,
        }, ckpt_dir / f"latest_{task_name}_{train_part}.pt")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n  Early stopping at epoch {epoch+1} (patience={patience})")
            print(f"  Best Fmax: {best_val_fmax:.4f} at epoch {best_epoch}")
            break
    
    # ── Save history ──
    with open(output_dir / f"history_{task_name}_{train_part}.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"  Training Complete: {task_name.upper()} ({train_part})")
    print(f"  Best Fmax: {best_val_fmax:.4f} at epoch {best_epoch}")
    print(f"  Ablation: {ablation_str}")
    print(f"  Checkpoints: {ckpt_dir}")
    print(f"{'='*60}")
    
    return best_val_fmax, best_epoch


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="HPUGO v13: GOBoost + HPUGO Training")
    
    # GOBoost model args
    register_logging_args(parser)
    register_layers_args(parser)
    register_models_args(parser)
    
    # Training args
    parser.add_argument("--AF2model", "-AF2m", default=False, type=bool)
    parser.add_argument("--batch_size", "-bs", type=int, default=32)
    parser.add_argument("--epochs", "-ep", type=int, default=200)
    parser.add_argument("--sub_function", "-sf", type=str, default="bp",
                        choices=["mf", "bp", "cc"])
    parser.add_argument("--train_part", "-tpt", type=str, default="All",
                        choices=["All", "Head", "Tail"])
    parser.add_argument("--seed", "-se", type=int, default=2024)
    parser.add_argument("--config-file", "-cfg", type=str,
                        default="./GOBoost/configs/best/cfg_protein_bp.py")
    parser.add_argument("--gpu-id", "-gid", type=int, default=0)
    parser.add_argument("--dataset_name", "-dname", type=str, default="protein")
    parser.add_argument("--dataset_subname", "--dsub", type=str, default=None)
    parser.add_argument("--runs", "-rn", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience")
    
    # Output
    parser.add_argument("--output-dir", type=str, default="output_v13")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint")
    
    # HPUGO ablation flags
    parser.add_argument("--no-hierarchy", action="store_true",
                        help="Disable DAG hierarchy constraint")
    parser.add_argument("--no-pu-reweight", action="store_true",
                        help="Disable PU-aware negative reweighting")
    parser.add_argument("--no-adaptive", action="store_true",
                        help="Disable adaptive long-tail boosting")
    parser.add_argument("--hierarchy-lambda", type=float, default=0.1,
                        help="Weight for hierarchy constraint loss")
    
    # GOBoost extras (needed by config loading)
    parser.add_argument("--record-graphs", "-rg", action="store_true")
    parser.add_argument("--save-model", "-sm", action="store_true")
    parser.add_argument("--load-model-path", "-lmp", type=str, default=None)
    parser.add_argument("--debug", "-de", action="store_true")
    parser.add_argument("--isTrain", "-isT", default=False, type=bool)
    
    args, graph_layer, graph_model = get_args_and_model(
        parser, layer_factory, model_factory
    )
    
    # Auto-select config based on sub_function
    if not hasattr(args, 'config_file') or args.config_file is None:
        args.config_file = f"./GOBoost/configs/best/cfg_protein_{args.sub_function}.py"
    
    set_global_seed(args)
    
    # Set up taichi (required by GOBoost)
    import taichi as ti
    ti.init(random_seed=args.seed)
    
    print(f"\n{'='*60}")
    print(f"  HPUGO v13 Pipeline")
    print(f"{'='*60}")
    print(f"  Ontology:  {args.sub_function.upper()}")
    print(f"  Part:      {args.train_part}")
    print(f"  Device:    {args.device}")
    print(f"  Batch:     {args.batch_size}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  HPUGO:     Hier={'ON' if not args.no_hierarchy else 'OFF'}, "
          f"PU={'ON' if not args.no_pu_reweight else 'OFF'}, "
          f"Adpt={'ON' if not args.no_adaptive else 'OFF'}")
    
    for run_id in range(args.runs):
        if args.runs > 1:
            print(f"\n--- Run {run_id + 1}/{args.runs} ---")
        run_training(args, graph_layer, graph_model)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
