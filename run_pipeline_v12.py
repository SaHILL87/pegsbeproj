"""
v12 Pipeline - HPUGO (Hierarchical Positive-Unlabeled Graph Optimization)

Complete pipeline for protein function prediction:
  Step 0: Generate v10 multi-chain graphs (optional, reuses pdb_to_pyg_v10)
  Step 1: Extract ESM2 per-residue embeddings (optional, reuses pdb_to_pyg_v11)
  Step 2: Train v12 model with HPUGO loss
  Step 3: Evaluate — compute Fmax and AUPR for MF/BP/CC

Usage:
    # Full pipeline:
    python run_pipeline_v12.py --pdb-dir pdbs --output-dir output_v12

    # Skip graph gen + ESM2 (already done):
    python run_pipeline_v12.py --skip-graph-gen --skip-esm2 \\
        --graphs-dir output_v10/graphs_v10 --output-dir output_v12

    # Test only (load best checkpoint, compute Fmax/AUPR):
    python run_pipeline_v12.py --test-only --output-dir output_v12

    # Ablation (no PU risk, no hierarchy):
    python run_pipeline_v12.py --no-pu --no-hierarchy --output-dir output_v12_ablation
"""

import argparse
import gc
import json
import os
import sys
import time
from copy import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Batch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        total = kwargs.get('total', None)
        if desc:
            print(f"  {desc} ({total or '?'} items)...")
        return iterable


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


# ═══════════════════════════════════════════════════════════════
#  Evaluation Metrics: Fmax and AUPR
# ═══════════════════════════════════════════════════════════════

def compute_fmax(predictions: np.ndarray, targets: np.ndarray, n_thresholds: int = 51):
    """
    Compute protein-centric Fmax.

    For each threshold t in [0, 1]:
        precision(t) = avg over proteins of (TP / (TP + FP))
        recall(t)    = avg over proteins of (TP / (TP + FN))
        F1(t)        = 2 * precision * recall / (precision + recall)
    Fmax = max over t of F1(t)

    Args:
        predictions: [N, C] predicted probabilities
        targets: [N, C] binary ground truth

    Returns:
        fmax, best_threshold, precision_at_best, recall_at_best
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    best_f1 = 0.0
    best_t = 0.5
    best_pr = (0.0, 0.0)

    for t in thresholds:
        preds_binary = (predictions >= t).astype(float)

        # per-protein metrics
        tp = (preds_binary * targets).sum(axis=1)
        fp = (preds_binary * (1 - targets)).sum(axis=1)
        fn = ((1 - preds_binary) * targets).sum(axis=1)

        # precision per protein (safe division)
        denom_p = tp + fp
        precision_per = np.divide(tp, denom_p, out=np.zeros_like(tp), where=denom_p > 0)

        # recall per protein (safe division)
        denom_r = tp + fn
        recall_per = np.divide(tp, denom_r, out=np.zeros_like(tp), where=denom_r > 0)

        # Only consider proteins that have at least one positive label
        has_pos = targets.sum(axis=1) > 0
        if has_pos.sum() == 0:
            continue

        # Also only consider where predictions were made for precision
        has_pred = preds_binary.sum(axis=1) > 0

        # Average precision over proteins that made predictions
        if has_pred.sum() > 0:
            avg_precision = precision_per[has_pred].mean()
        else:
            avg_precision = 0.0

        # Average recall over proteins with positives
        avg_recall = recall_per[has_pos].mean()

        if avg_precision + avg_recall > 0:
            f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
        else:
            f1 = 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            best_pr = (avg_precision, avg_recall)

    return best_f1, best_t, best_pr[0], best_pr[1]


def compute_aupr(predictions: np.ndarray, targets: np.ndarray):
    """
    Compute term-centric AUPR (Area Under Precision-Recall Curve).

    Averages AUPR across all terms that have at least one positive.

    Returns:
        mean_aupr, per_term_auprs (list)
    """
    n_terms = predictions.shape[1]
    auprs = []

    for t in range(n_terms):
        y_true = targets[:, t]
        y_score = predictions[:, t]

        # Skip terms with no positives
        if y_true.sum() == 0:
            continue

        # Sort by decreasing score
        desc_idx = np.argsort(-y_score)
        y_true_sorted = y_true[desc_idx]

        # Compute precision-recall curve
        tp_cumsum = np.cumsum(y_true_sorted)
        total_pos = y_true.sum()
        n_retrieved = np.arange(1, len(y_true_sorted) + 1)

        precision = tp_cumsum / n_retrieved
        recall = tp_cumsum / total_pos

        # AUPR via trapezoidal integration
        # Prepend (recall=0, precision=1) for proper area calculation
        recall_ext = np.concatenate([[0.0], recall])
        precision_ext = np.concatenate([[1.0], precision])

        aupr = np.trapz(precision_ext, recall_ext)
        auprs.append(aupr)

    mean_aupr = np.mean(auprs) if auprs else 0.0
    return mean_aupr, auprs


# ═══════════════════════════════════════════════════════════════
#  Collation + ESM2 Loading
# ═══════════════════════════════════════════════════════════════

def custom_collate_v12(data_list):
    """Custom collate for v12 graphs — handles labels and string attrs."""
    y_mf_list, y_bp_list, y_cc_list = [], [], []
    graph_ids = []
    clean_data_list = []

    for data in data_list:
        if data is None:
            continue
        data_copy = copy(data)

        if hasattr(data, 'y_mf'):
            y_mf_list.append(data.y_mf)
            y_bp_list.append(data.y_bp)
            y_cc_list.append(data.y_cc)
            del data_copy.y_mf
            del data_copy.y_bp
            del data_copy.y_cc

        if hasattr(data, 'graph_id'):
            graph_ids.append(data.graph_id)
            del data_copy.graph_id

        for attr in ['chain_ids', 'pdb_id', 'chain_id', 'num_chains']:
            if hasattr(data_copy, attr):
                delattr(data_copy, attr)

        clean_data_list.append(data_copy)

    if not clean_data_list:
        return None

    batch = Batch.from_data_list(clean_data_list)

    if y_mf_list:
        batch.y_mf = torch.stack(y_mf_list)
        batch.y_bp = torch.stack(y_bp_list)
        batch.y_cc = torch.stack(y_cc_list)

    if graph_ids:
        batch.graph_id = graph_ids

    return batch


class ESM2EmbeddingLoader:
    """Loads pre-computed ESM2 embeddings for PDB structures."""

    def __init__(self, esm2_dir: str, esm_dim: int = 1280):
        self.esm2_dir = Path(esm2_dir) if esm2_dir else None
        self.esm_dim = esm_dim
        self.available = self.esm2_dir is not None and self.esm2_dir.exists()
        self._index = {}
        self._hits = 0
        self._misses = 0

        if self.available:
            # Try to load index
            index_file = self.esm2_dir / "esm2_index.json"
            if index_file.exists():
                with open(index_file) as f:
                    idx_data = json.load(f)
                if 'embeddings' in idx_data:
                    self._index = idx_data['embeddings']

    def get_embedding(self, pdb_id: str, num_nodes: int) -> torch.Tensor:
        """Load ESM2 embedding for a PDB, or return zeros."""
        if not self.available:
            return torch.zeros(num_nodes, self.esm_dim)

        # Try direct file lookup
        for ext in ['.pt', '.pth']:
            emb_file = self.esm2_dir / f"{pdb_id}{ext}"
            if emb_file.exists():
                try:
                    emb = torch.load(emb_file, map_location='cpu', weights_only=False)
                    if isinstance(emb, dict):
                        emb = emb.get('embedding', emb.get('embeddings', None))
                    if emb is not None and emb.size(0) == num_nodes:
                        self._hits += 1
                        return emb.float()
                    elif emb is not None:
                        # Truncate or pad to match
                        if emb.size(0) > num_nodes:
                            self._hits += 1
                            return emb[:num_nodes].float()
                        else:
                            padded = torch.zeros(num_nodes, self.esm_dim)
                            padded[:emb.size(0)] = emb.float()
                            self._hits += 1
                            return padded
                except Exception:
                    pass

        # Try index-based loading
        if pdb_id in self._index:
            info = self._index[pdb_id]
            batch_file = self.esm2_dir / info.get('file', '')
            if batch_file.exists():
                try:
                    batch_data = torch.load(batch_file, map_location='cpu',
                                            weights_only=False)
                    idx = info.get('index', 0)
                    if isinstance(batch_data, list) and idx < len(batch_data):
                        emb = batch_data[idx]
                        if isinstance(emb, dict):
                            emb = emb.get('embedding', emb.get('embeddings'))
                        if emb is not None:
                            if emb.size(0) >= num_nodes:
                                self._hits += 1
                                return emb[:num_nodes].float()
                            else:
                                padded = torch.zeros(num_nodes, self.esm_dim)
                                padded[:emb.size(0)] = emb.float()
                                self._hits += 1
                                return padded
                except Exception:
                    pass

        self._misses += 1
        return torch.zeros(num_nodes, self.esm_dim)

    def get_batch_embeddings(self, graph_ids, num_nodes_list):
        """Load ESM2 embeddings for a batch of graphs."""
        embeddings = []
        for gid, nn in zip(graph_ids, num_nodes_list):
            # Extract PDB ID from chain ID (e.g., "1A2B-A" -> "1A2B" or "1A2B")
            pdb_id = gid.split('-')[0] if '-' in gid else gid
            embeddings.append(self.get_embedding(pdb_id, nn))
        return torch.cat(embeddings, dim=0)  # [total_nodes, esm_dim]

    def get_stats(self):
        total = self._hits + self._misses
        return {
            'hits': self._hits,
            'misses': self._misses,
            'coverage': self._hits / max(total, 1),
        }


# ═══════════════════════════════════════════════════════════════
#  Step 0: Graph Generation
# ═══════════════════════════════════════════════════════════════

def run_graph_generation(pdb_dir, output_dir, **kwargs):
    """Generate v10 multi-chain graphs."""
    print("\n" + "=" * 60)
    print("STEP 0: Generate v10 Graphs")
    print("=" * 60)

    graphs_dir = Path(output_dir) / "graphs_v10"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    from pdb_to_pyg_v10 import main as v10_main
    # Run v10 graph generation
    sys.argv = [
        'pdb_to_pyg_v10.py',
        '--pdb-dir', str(pdb_dir),
        '--output-dir', str(graphs_dir),
    ]
    for k, v in kwargs.items():
        sys.argv.extend([f'--{k}', str(v)])

    v10_main()
    return str(graphs_dir)


# ═══════════════════════════════════════════════════════════════
#  Step 1: ESM2 Extraction
# ═══════════════════════════════════════════════════════════════

def run_esm2_extraction(output_dir, pdb_dir=None, graphs_dir=None,
                        esm2_model="esm2_t33_650M_UR50D", device="cuda",
                        resume=True):
    """Extract ESM2 embeddings (delegated to pdb_to_pyg_v11)."""
    print("\n" + "=" * 60)
    print("STEP 1: Extract ESM2 Embeddings")
    print("=" * 60)

    from pdb_to_pyg_v11 import (
        ESM2ExtractorV11, ESM2_MODELS,
        extract_from_pdb_files, extract_from_graph_files,
    )

    esm2_dir = Path(output_dir) / "esm2_embeddings"
    esm2_dir.mkdir(parents=True, exist_ok=True)

    extractor = ESM2ExtractorV11(
        model_name=esm2_model, device=device,
        max_length=1022, half_precision=True,
    )

    if pdb_dir and Path(pdb_dir).exists():
        extract_from_pdb_files(
            pdb_dir=pdb_dir, output_dir=str(esm2_dir),
            extractor=extractor, resume=resume,
        )
    elif graphs_dir and Path(graphs_dir).exists():
        extract_from_graph_files(
            graphs_dir=graphs_dir, output_dir=str(esm2_dir),
            extractor=extractor, resume=resume,
        )
    else:
        print("  [WARN] No source for ESM2 extraction")
        return str(esm2_dir)

    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return str(esm2_dir)


# ═══════════════════════════════════════════════════════════════
#  Step 2: Training
# ═══════════════════════════════════════════════════════════════

def run_training(
    graphs_dir: str,
    output_dir: str,
    annotation_file: str,
    obo_file: str = "go-basic.obo",
    esm2_dir: str = None,
    esm2_dim: int = 1280,
    train_split: str = None,
    valid_split: str = None,
    test_split: str = None,
    epochs: int = 100,
    vram_gb: float = 12.0,
    batch_size: int = None,
    accum_steps: int = None,
    lr: float = 5e-4,
    use_amp: bool = True,
    # Ablation flags
    use_pu: bool = True,
    use_hierarchy: bool = True,
    use_uncertainty: bool = True,
    use_adaptive: bool = True,
    lambda_hier: float = 0.1,
    resume: str = None,
):
    """Train v12 (HPUGO) model."""
    print("\n" + "=" * 60)
    print("STEP 2: Train v12 Model (HPUGO)")
    print("=" * 60)

    from dataset_v10 import MultiChainAnnotationParser, custom_collate_v10
    from dataset import ProteinGODataset, load_split_file
    from model_v12 import create_v12_model, create_hpugo_loss, count_parameters
    from go_dag import (
        parse_go_obo, build_all_hierarchy_edges, compute_label_frequencies
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    # ── VRAM-based defaults ──
    if batch_size is None:
        batch_size = 8 if vram_gb >= 12.0 else (4 if vram_gb >= 8.0 else 2)
    if accum_steps is None:
        accum_steps = 4 if vram_gb >= 12.0 else (8 if vram_gb >= 8.0 else 16)

    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── Parse annotations ──
    print("\n  Parsing annotations...")
    parser = MultiChainAnnotationParser(annotation_file)
    num_mf, num_bp, num_cc = parser.num_mf, parser.num_bp, parser.num_cc
    print(f"  Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")

    # ── Load splits ──
    print("\n  Loading data splits...")
    if train_split and Path(train_split).exists():
        train_ids = load_split_file(train_split)
        val_ids = load_split_file(valid_split) if valid_split else []
        test_ids = load_split_file(test_split) if test_split else []
        print(f"  Using split files: train={len(train_ids)}, "
              f"val={len(val_ids)}, test={len(test_ids)}")
    else:
        # Auto-split from available graphs
        from dataset import create_data_splits

        # Get graph IDs from graph index
        graph_index_file = Path(graphs_dir) / "graph_index.json"
        if graph_index_file.exists():
            with open(graph_index_file) as f:
                graph_index = json.load(f)
            available_ids = set(graph_index.keys())
        else:
            available_ids = set(parser.get_graph_ids())

        annotated_ids = set(parser.get_graph_ids())
        usable_ids = list(available_ids.intersection(annotated_ids))
        print(f"  Available: {len(available_ids)}, Annotated: {len(annotated_ids)}, "
              f"Usable: {len(usable_ids)}")

        train_ids, val_ids, test_ids = create_data_splits(
            usable_ids, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42
        )

    # ── Create datasets ──
    print("\n  Creating datasets...")
    train_dataset = ProteinGODataset(graphs_dir, parser, train_ids)
    val_dataset = ProteinGODataset(graphs_dir, parser, val_ids) if val_ids else None
    test_dataset = ProteinGODataset(graphs_dir, parser, test_ids) if test_ids else None

    eval_batch = max(batch_size // 2, 1)
    train_loader = TorchDataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True,
        collate_fn=custom_collate_v12,
    )
    val_loader = TorchDataLoader(
        val_dataset, batch_size=eval_batch, shuffle=False,
        num_workers=0, pin_memory=True,
        collate_fn=custom_collate_v12,
    ) if val_dataset else None
    test_loader = TorchDataLoader(
        test_dataset, batch_size=eval_batch, shuffle=False,
        num_workers=0, pin_memory=True,
        collate_fn=custom_collate_v12,
    ) if test_dataset else None

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset) if val_dataset else 0}, "
          f"Test: {len(test_dataset) if test_dataset else 0}")
    print(f"  Batch: {batch_size}, Accum: {accum_steps}, "
          f"Effective: {batch_size * accum_steps}")

    # ── ESM2 loader ──
    esm_loader = ESM2EmbeddingLoader(esm2_dir, esm_dim=esm2_dim) if esm2_dir else None
    if esm_loader and esm_loader.available:
        print(f"  ESM2: available (dim={esm2_dim})")
    else:
        print(f"  ESM2: NOT AVAILABLE (will use zeros)")

    # ── Parse GO DAG hierarchy ──
    print("\n  Parsing GO hierarchy...")
    hierarchy_edges = {'mf': None, 'bp': None, 'cc': None}
    if use_hierarchy and Path(obo_file).exists():
        obo_data = parse_go_obo(obo_file)
        hier = build_all_hierarchy_edges(parser, obo_data)
        hierarchy_edges = hier
        del obo_data
    elif use_hierarchy:
        print(f"  [WARN] OBO file not found: {obo_file}, disabling hierarchy")
        use_hierarchy = False

    # ── Compute label frequencies for PU priors ──
    print("  Computing label frequencies...")
    label_freqs = compute_label_frequencies(parser, train_ids)

    # ── Build model ──
    print("\n  Creating v12 model...")
    model = create_v12_model(
        n_mf=num_mf, n_bp=num_bp, n_cc=num_cc,
        vram_gb=vram_gb, esm_dim=esm2_dim,
        use_uncertainty=use_uncertainty,
    )
    model = model.to(device)
    total_params = count_parameters(model)
    print(f"  Parameters: {total_params:,}")

    # ── Build loss ──
    print("  Creating HPUGO loss...")

    def make_hier_tensor(ont_key):
        if hierarchy_edges.get(ont_key) is not None:
            c, p = hierarchy_edges[ont_key]
            if len(c) > 0:
                return torch.stack([c, p], dim=0)
        return None

    loss_fn = create_hpugo_loss(
        n_mf=num_mf, n_bp=num_bp, n_cc=num_cc,
        prior_mf=label_freqs['mf'],
        prior_bp=label_freqs['bp'],
        prior_cc=label_freqs['cc'],
        hierarchy_edges_mf=make_hier_tensor('mf'),
        hierarchy_edges_bp=make_hier_tensor('bp'),
        hierarchy_edges_cc=make_hier_tensor('cc'),
        hierarchy_lambda=lambda_hier,
        use_pu=use_pu,
        use_hierarchy=use_hierarchy,
        use_uncertainty=use_uncertainty,
        use_adaptive_weight=use_adaptive,
    ).to(device)

    ablation_str = (f"PU={'ON' if use_pu else 'off'}, "
                    f"Hier={'ON' if use_hierarchy else 'off'}, "
                    f"Unc={'ON' if use_uncertainty else 'off'}, "
                    f"Adpt={'ON' if use_adaptive else 'off'}")
    print(f"  Ablation: {ablation_str}")

    # ── Optimizer + Scheduler ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=7, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and device.type == 'cuda'))

    # ── Resume ──
    start_epoch = 0
    best_val_fmax = 0.0
    if resume and Path(resume).exists():
        print(f"\n  Resuming from: {resume}")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_fmax = ckpt.get('best_val_fmax', 0.0)
        print(f"  Resumed at epoch {start_epoch}, best_val_fmax={best_val_fmax:.4f}")

    # ══════════════════════════════════════════════════════════
    #  Training Loop
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  Starting training: {epochs} epochs, lr={lr}")
    print(f"{'='*60}\n")

    patience = 20
    patience_counter = 0
    train_start = time.time()

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()

        # ── Train ──
        model.train()
        train_loss = 0.0
        train_steps = 0
        optimizer.zero_grad()

        train_pbar = tqdm(
            train_loader, desc=f"  Epoch {epoch+1:3d}/{epochs} [train]",
            leave=False, unit="batch"
        )
        for step, batch in enumerate(train_pbar):
            if batch is None:
                continue

            batch = batch.to(device)

            # Get ESM2 embeddings
            esm_emb = None
            if esm_loader and esm_loader.available and hasattr(batch, 'graph_id'):
                # Count nodes per graph
                batch_idx = batch.batch
                num_graphs = batch_idx.max().item() + 1
                nodes_per_graph = []
                for g in range(num_graphs):
                    nodes_per_graph.append((batch_idx == g).sum().item())
                esm_emb = esm_loader.get_batch_embeddings(
                    batch.graph_id, nodes_per_graph
                ).to(device)

            # Forward pass
            with torch.amp.autocast('cuda', enabled=(use_amp and device.type == 'cuda')):
                output = model(
                    batch.x, batch.edge_index, batch.batch,
                    edge_attr=getattr(batch, 'edge_attr', None),
                    chain_idx=getattr(batch, 'chain_idx', None),
                    esm_emb=esm_emb,
                )

                # Unpack outputs
                if use_uncertainty:
                    logits_mf, logvar_mf, logits_bp, logvar_bp, logits_cc, logvar_cc = output
                else:
                    logits_mf, logits_bp, logits_cc = output
                    logvar_mf = logvar_bp = logvar_cc = None

                # Compute loss
                total_loss, stats = loss_fn(
                    logits_mf, batch.y_mf,
                    logits_bp, batch.y_bp,
                    logits_cc, batch.y_cc,
                    logvar_mf, logvar_bp, logvar_cc,
                )
                total_loss = total_loss / accum_steps

            scaler.scale(total_loss).backward()

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += total_loss.item() * accum_steps
            train_steps += 1

            # Update progress bar
            if train_steps > 0:
                train_pbar.set_postfix(
                    loss=f"{train_loss/train_steps:.4f}",
                    refresh=False
                )

            # Memory management
            if step % 100 == 0 and device.type == 'cuda':
                torch.cuda.empty_cache()

        train_pbar.close()
        avg_train_loss = train_loss / max(train_steps, 1)

        # ── Validate ──
        val_fmax = 0.0
        val_loss = 0.0
        if val_loader is not None:
            val_results = evaluate(model, val_loader, loss_fn, esm_loader,
                                   device, use_amp, use_uncertainty, parser)
            val_fmax = val_results['combined_fmax']
            val_loss = val_results['avg_loss']

        # Note: adaptive weighting updates via the loss forward pass automatically.

        # ── Scheduler step ──
        scheduler.step(val_fmax)

        # ── Logging ──
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d}/{epochs} | "
              f"loss={avg_train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | "
              f"val_fmax={val_fmax:.4f} | "
              f"lr={current_lr:.2e} | "
              f"time={format_time(epoch_time)}")

        # ── Checkpointing ──
        ckpt_data = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_fmax': best_val_fmax,
            'train_loss': avg_train_loss,
            'val_fmax': val_fmax,
            'config': model.config,
        }
        torch.save(ckpt_data, checkpoint_dir / "latest.pt")

        if val_fmax > best_val_fmax:
            best_val_fmax = val_fmax
            torch.save(ckpt_data, checkpoint_dir / "best.pt")
            patience_counter = 0
            print(f"    >> New best val_fmax: {best_val_fmax:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  Early stopping at epoch {epoch+1} "
                      f"(patience={patience})")
                break

    total_time = time.time() - train_start
    print(f"\n  Training complete in {format_time(total_time)}")
    print(f"  Best val_fmax: {best_val_fmax:.4f}")

    return {
        'best_val_fmax': best_val_fmax,
        'total_time': total_time,
        'final_epoch': epoch + 1,
    }


def evaluate(model, data_loader, loss_fn, esm_loader, device,
             use_amp, use_uncertainty, parser):
    """Run evaluation, computing loss + Fmax for each ontology."""
    model.eval()
    all_preds = {'mf': [], 'bp': [], 'cc': []}
    all_labels = {'mf': [], 'bp': [], 'cc': []}
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in data_loader:
            if batch is None:
                continue
            batch = batch.to(device)

            # ESM2
            esm_emb = None
            if esm_loader and esm_loader.available and hasattr(batch, 'graph_id'):
                batch_idx = batch.batch
                num_graphs = batch_idx.max().item() + 1
                nodes_per_graph = [(batch_idx == g).sum().item()
                                   for g in range(num_graphs)]
                esm_emb = esm_loader.get_batch_embeddings(
                    batch.graph_id, nodes_per_graph
                ).to(device)

            with torch.amp.autocast('cuda',
                                    enabled=(use_amp and device.type == 'cuda')):
                output = model(
                    batch.x, batch.edge_index, batch.batch,
                    edge_attr=getattr(batch, 'edge_attr', None),
                    chain_idx=getattr(batch, 'chain_idx', None),
                    esm_emb=esm_emb,
                )

                if use_uncertainty:
                    logits_mf, logvar_mf, logits_bp, logvar_bp, logits_cc, logvar_cc = output
                else:
                    logits_mf, logits_bp, logits_cc = output
                    logvar_mf = logvar_bp = logvar_cc = None

                loss, _ = loss_fn(
                    logits_mf, batch.y_mf,
                    logits_bp, batch.y_bp,
                    logits_cc, batch.y_cc,
                    logvar_mf, logvar_bp, logvar_cc,
                )
                total_loss += loss.item()
                n_batches += 1

            # Collect predictions
            all_preds['mf'].append(torch.sigmoid(logits_mf).cpu().numpy())
            all_preds['bp'].append(torch.sigmoid(logits_bp).cpu().numpy())
            all_preds['cc'].append(torch.sigmoid(logits_cc).cpu().numpy())
            all_labels['mf'].append(batch.y_mf.cpu().numpy())
            all_labels['bp'].append(batch.y_bp.cpu().numpy())
            all_labels['cc'].append(batch.y_cc.cpu().numpy())

    results = {'avg_loss': total_loss / max(n_batches, 1)}

    fmax_sum = 0
    for ont in ['mf', 'bp', 'cc']:
        if all_preds[ont]:
            preds = np.concatenate(all_preds[ont], axis=0)
            labels = np.concatenate(all_labels[ont], axis=0)
            fmax, best_t, prec, rec = compute_fmax(preds, labels)
            results[f'{ont}_fmax'] = fmax
            results[f'{ont}_threshold'] = best_t
            results[f'{ont}_precision'] = prec
            results[f'{ont}_recall'] = rec
            fmax_sum += fmax
        else:
            results[f'{ont}_fmax'] = 0.0
            fmax_sum += 0.0

    results['combined_fmax'] = fmax_sum / 3.0
    return results


# ═══════════════════════════════════════════════════════════════
#  Step 3: Full Test Evaluation (Fmax + AUPR)
# ═══════════════════════════════════════════════════════════════

def run_evaluation(
    model, test_loader, loss_fn, esm_loader, device,
    use_amp, use_uncertainty, parser, output_dir,
):
    """Full evaluation with Fmax and AUPR for each ontology."""
    print("\n" + "=" * 60)
    print("STEP 3: Evaluate (Fmax + AUPR)")
    print("=" * 60)

    model.eval()
    all_preds = {'mf': [], 'bp': [], 'cc': []}
    all_labels = {'mf': [], 'bp': [], 'cc': []}

    print("  Running inference on test set...")
    with torch.no_grad():
        for batch in test_loader:
            if batch is None:
                continue
            batch = batch.to(device)

            esm_emb = None
            if esm_loader and esm_loader.available and hasattr(batch, 'graph_id'):
                batch_idx = batch.batch
                num_graphs = batch_idx.max().item() + 1
                nodes_per_graph = [(batch_idx == g).sum().item()
                                   for g in range(num_graphs)]
                esm_emb = esm_loader.get_batch_embeddings(
                    batch.graph_id, nodes_per_graph
                ).to(device)

            with torch.amp.autocast('cuda',
                                    enabled=(use_amp and device.type == 'cuda')):
                output = model(
                    batch.x, batch.edge_index, batch.batch,
                    edge_attr=getattr(batch, 'edge_attr', None),
                    chain_idx=getattr(batch, 'chain_idx', None),
                    esm_emb=esm_emb,
                )

                if use_uncertainty:
                    logits_mf, _, logits_bp, _, logits_cc, _ = output
                else:
                    logits_mf, logits_bp, logits_cc = output

            all_preds['mf'].append(torch.sigmoid(logits_mf).cpu().numpy())
            all_preds['bp'].append(torch.sigmoid(logits_bp).cpu().numpy())
            all_preds['cc'].append(torch.sigmoid(logits_cc).cpu().numpy())
            all_labels['mf'].append(batch.y_mf.cpu().numpy())
            all_labels['bp'].append(batch.y_bp.cpu().numpy())
            all_labels['cc'].append(batch.y_cc.cpu().numpy())

    # ── Compute metrics ──
    results = {}
    print(f"\n  {'Ontology':<8} {'Fmax':>8} {'Threshold':>10} "
          f"{'Prec':>8} {'Recall':>8} {'AUPR':>8}")
    print("  " + "-" * 52)

    fmax_sum = 0.0
    aupr_sum = 0.0
    for ont in ['mf', 'bp', 'cc']:
        preds = np.concatenate(all_preds[ont], axis=0)
        labels = np.concatenate(all_labels[ont], axis=0)

        fmax, best_t, prec, rec = compute_fmax(preds, labels)
        mean_aupr, _ = compute_aupr(preds, labels)

        results[ont] = {
            'fmax': float(fmax),
            'threshold': float(best_t),
            'precision': float(prec),
            'recall': float(rec),
            'aupr': float(mean_aupr),
            'n_samples': int(preds.shape[0]),
            'n_terms': int(preds.shape[1]),
        }

        fmax_sum += fmax
        aupr_sum += mean_aupr

        print(f"  {ont.upper():<8} {fmax:>8.4f} {best_t:>10.2f} "
              f"{prec:>8.4f} {rec:>8.4f} {mean_aupr:>8.4f}")

    combined_fmax = fmax_sum / 3.0
    combined_aupr = aupr_sum / 3.0
    results['combined_fmax'] = float(combined_fmax)
    results['combined_aupr'] = float(combined_aupr)

    print("  " + "-" * 52)
    print(f"  {'Avg':<8} {combined_fmax:>8.4f} {'':>10} "
          f"{'':>8} {'':>8} {combined_aupr:>8.4f}")

    # ESM2 stats
    if esm_loader:
        esm_stats = esm_loader.get_stats()
        results['esm2_coverage'] = esm_stats['coverage']
        print(f"\n  ESM2 coverage: {100*esm_stats['coverage']:.1f}% "
              f"({esm_stats['hits']}/{esm_stats['hits']+esm_stats['misses']})")

    # Save results
    results_path = Path(output_dir) / "checkpoints" / "test_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    return results


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="v12 Pipeline - HPUGO Protein Function Prediction"
    )

    # Paths
    p.add_argument("--pdb-dir", default="pdbs")
    p.add_argument("--output-dir", default="output_v12")
    p.add_argument("--graphs-dir", default=None,
                   help="Pre-built v10 graphs directory")
    p.add_argument("--annotation-file",
                   default="nrPDB-GO_2019.06.18_annot.tsv")
    p.add_argument("--obo-file", default="go-basic.obo",
                   help="GO OBO file for hierarchy")
    p.add_argument("--esm2-dir", default=None,
                   help="Pre-computed ESM2 embeddings directory")

    # Split files
    p.add_argument("--train-split", default="nrPDB-GO_2019.06.18_train.txt")
    p.add_argument("--valid-split", default="nrPDB-GO_2019.06.18_valid.txt")
    p.add_argument("--test-split", default="nrPDB-GO_2019.06.18_test.txt")

    # Training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--accum-steps", type=int, default=None)
    p.add_argument("--vram-gb", type=float, default=12.0)
    p.add_argument("--esm2-dim", type=int, default=1280)

    # Pipeline control
    p.add_argument("--skip-graph-gen", action="store_true")
    p.add_argument("--skip-esm2", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--test-only", action="store_true")
    p.add_argument("--resume", action="store_true")

    # Ablation flags
    p.add_argument("--no-pu", action="store_true",
                   help="Disable PU risk estimation (use BCE)")
    p.add_argument("--no-hierarchy", action="store_true",
                   help="Disable DAG hierarchy constraint")
    p.add_argument("--no-uncertainty", action="store_true",
                   help="Disable uncertainty modeling")
    p.add_argument("--no-adaptive", action="store_true",
                   help="Disable adaptive long-tail weighting")
    p.add_argument("--no-amp", action="store_true",
                   help="Disable mixed precision")
    p.add_argument("--lambda-hier", type=float, default=0.1,
                   help="Weight for hierarchy constraint")

    # ESM2 extraction
    p.add_argument("--esm2-model", default="esm2_t33_650M_UR50D")
    p.add_argument("--esm2-device", default="cuda")

    args = p.parse_args()

    print("=" * 60)
    print("  v12 Pipeline - HPUGO")
    print("  Hierarchical Positive-Unlabeled Graph Optimization")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    pipeline_log = {
        'start_time': datetime.now().isoformat(),
        'version': 'v12',
        'ablation': {
            'use_pu': not args.no_pu,
            'use_hierarchy': not args.no_hierarchy,
            'use_uncertainty': not args.no_uncertainty,
            'use_adaptive': not args.no_adaptive,
        },
    }

    # Determine graphs directory
    graphs_dir = args.graphs_dir
    if graphs_dir is None:
        graphs_dir = str(Path(args.output_dir) / "graphs_v10")

    esm2_dir = args.esm2_dir
    if esm2_dir is None:
        esm2_dir = str(Path(args.output_dir) / "esm2_embeddings")

    # ── Step 0: Graph generation ──
    def _has_graph_files(d):
        p = Path(d)
        if not p.exists():
            return False
        return any(p.glob('batch_*.pt')) or any(p.glob('*.pt'))

    if not args.skip_graph_gen and not args.test_only and not args.train_only:
        if not _has_graph_files(graphs_dir):
            graphs_dir = run_graph_generation(args.pdb_dir, args.output_dir)
        else:
            print(f"\n  [INFO] Graphs exist at {graphs_dir}, skipping generation")

    if not Path(graphs_dir).exists():
        print(f"\n  [ERROR] Graphs directory not found: {graphs_dir}")
        print("  Use --graphs-dir to specify, or remove --skip-graph-gen")
        sys.exit(1)

    # ── Step 1: ESM2 extraction ──
    if not args.skip_esm2 and not args.test_only and not args.train_only:
        esm2_path = Path(esm2_dir)
        existing_count = len(list(esm2_path.glob("*.pt"))) if esm2_path.exists() else 0
        print(f"\n  [INFO] ESM2 dir: {esm2_dir} ({existing_count} embeddings exist)")
        print(f"  [INFO] Running ESM2 extraction with resume (will skip existing)...")
        esm2_dir = run_esm2_extraction(
            args.output_dir,
            pdb_dir=args.pdb_dir,
            graphs_dir=graphs_dir,
            esm2_model=args.esm2_model,
            device=args.esm2_device,
            resume=True,
        )

    # ── Step 2: Training ──
    if not args.test_only:
        resume_path = None
        if args.resume:
            for ckpt_name in ['latest.pt', 'best.pt']:
                p_ckpt = Path(args.output_dir) / "checkpoints" / ckpt_name
                if p_ckpt.exists():
                    resume_path = str(p_ckpt)
                    break

        train_result = run_training(
            graphs_dir=graphs_dir,
            output_dir=args.output_dir,
            annotation_file=args.annotation_file,
            obo_file=args.obo_file,
            esm2_dir=esm2_dir,
            esm2_dim=args.esm2_dim,
            train_split=args.train_split,
            valid_split=args.valid_split,
            test_split=args.test_split,
            epochs=args.epochs,
            vram_gb=args.vram_gb,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            lr=args.lr,
            use_amp=not args.no_amp,
            use_pu=not args.no_pu,
            use_hierarchy=not args.no_hierarchy,
            use_uncertainty=not args.no_uncertainty,
            use_adaptive=not args.no_adaptive,
            lambda_hier=args.lambda_hier,
            resume=resume_path,
        )
        pipeline_log['training'] = train_result

    # ── Step 3: Evaluation ──
    print("\n  Loading best model for final evaluation...")
    best_path = Path(args.output_dir) / "checkpoints" / "best.pt"
    if not best_path.exists():
        latest_path = Path(args.output_dir) / "checkpoints" / "latest.pt"
        if latest_path.exists():
            best_path = latest_path
        else:
            print("  [ERROR] No checkpoint found for evaluation")
            sys.exit(1)

    # Reload model for evaluation
    from dataset_v10 import MultiChainAnnotationParser
    from dataset import ProteinGODataset, load_split_file
    from model_v12 import create_v12_model, create_hpugo_loss
    from go_dag import parse_go_obo, build_all_hierarchy_edges, compute_label_frequencies

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parser = MultiChainAnnotationParser(args.annotation_file)

    # Load test split
    if args.test_split and Path(args.test_split).exists():
        test_ids = load_split_file(args.test_split)
    else:
        test_ids = parser.get_graph_ids()[-1000:]  # fallback

    test_dataset = ProteinGODataset(graphs_dir, parser, test_ids)
    eval_bs = max((args.batch_size or 8) // 2, 1)
    test_loader = TorchDataLoader(
        test_dataset, batch_size=eval_bs, shuffle=False,
        num_workers=0, pin_memory=True,
        collate_fn=custom_collate_v12,
    )

    # Load checkpoint
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    config = ckpt.get('config', {})

    model = create_v12_model(
        n_mf=parser.num_mf, n_bp=parser.num_bp, n_cc=parser.num_cc,
        vram_gb=args.vram_gb, esm_dim=args.esm2_dim,
        use_uncertainty=not args.no_uncertainty,
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    # Build loss for eval
    label_freqs = compute_label_frequencies(parser)
    hierarchy_edges = {'mf': None, 'bp': None, 'cc': None}
    if not args.no_hierarchy and Path(args.obo_file).exists():
        obo_data = parse_go_obo(args.obo_file)
        hierarchy_edges = build_all_hierarchy_edges(parser, obo_data)

    def make_hier_tensor(ont_key):
        if hierarchy_edges.get(ont_key) is not None:
            c, p_idx = hierarchy_edges[ont_key]
            if len(c) > 0:
                return torch.stack([c, p_idx], dim=0)
        return None

    loss_fn = create_hpugo_loss(
        n_mf=parser.num_mf, n_bp=parser.num_bp, n_cc=parser.num_cc,
        prior_mf=label_freqs['mf'],
        prior_bp=label_freqs['bp'],
        prior_cc=label_freqs['cc'],
        hierarchy_edges_mf=make_hier_tensor('mf'),
        hierarchy_edges_bp=make_hier_tensor('bp'),
        hierarchy_edges_cc=make_hier_tensor('cc'),
        use_pu=not args.no_pu,
        use_hierarchy=not args.no_hierarchy,
        use_uncertainty=not args.no_uncertainty,
        use_adaptive_weight=not args.no_adaptive,
    ).to(device)

    esm_loader = ESM2EmbeddingLoader(esm2_dir, esm_dim=args.esm2_dim)

    test_results = run_evaluation(
        model, test_loader, loss_fn, esm_loader, device,
        use_amp=not args.no_amp,
        use_uncertainty=not args.no_uncertainty,
        parser=parser,
        output_dir=args.output_dir,
    )
    pipeline_log['test_results'] = test_results

    # ── Save pipeline log ──
    log_path = Path(args.output_dir) / "pipeline_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(pipeline_log, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"  v12 (HPUGO) Pipeline Complete")
    print(f"  Combined Fmax: {test_results.get('combined_fmax', 0):.4f}")
    print(f"  Combined AUPR: {test_results.get('combined_aupr', 0):.4f}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Log saved: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
