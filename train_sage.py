"""
A/B Test Training Script: GraphSAGE vs GINEConv

EXPERIMENT PURPOSE:
==================
Clean A/B comparison to test if GraphSAGE aggregation improves over GINEConv baseline.

CONFIGURATION:
=============
- Model: SAGEProteinGNN (from model_sage.py)
- IDENTICAL training settings to train_v2.py baseline
- NO edge features (intentional for this experiment)
- Same optimizer, LR, batch size, epochs, loss function
- Same train/val/test splits

DECISION RULE:
=============
After evaluation, compare with v2 baseline:
- If MF or Combined Fmax improves by ≥ 0.02 → keep GraphSAGE
- Otherwise → discard and revert to GINEConv

OUTPUT:
======
All results stored in output_sage/ to avoid overwriting baseline.
"""

import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from config import Config, MemoryConfig, TrainingConfig
from dataset import get_dataloaders, ProteinGODataset
from go_annotations import GOAnnotationParser

# Import GraphSAGE model
from model_sage import SAGEProteinGNN, create_sage_model, count_parameters

# Import metrics from train_v2
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_v2 import compute_metrics, compute_fmax, MemoryTracker


def train_sage_model(
    graphs_dir: str,
    annotation_file: str,
    output_dir: str = 'output_sage',
    batch_size: int = 4,
    hidden_channels: int = 128,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    gradient_accumulation: int = 8,
    resume_from: Optional[str] = None,
    max_nodes: int = 1000,
    max_edges: int = 20000,
    use_amp: bool = False
):
    """
    Train GraphSAGE model with IDENTICAL settings to v2 baseline.
    
    All outputs stored in output_sage/ to preserve baseline results.
    """
    # Create output directories
    output_path = Path(output_dir)
    checkpoint_dir = output_path / 'checkpoints'
    logs_dir = output_path / 'logs'
    
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("GraphSAGE A/B Test - Training")
    print(f"{'='*70}")
    
    print("\n[EXPERIMENT SETTINGS]")
    print(f"  Model: GraphSAGE (SAGEConv with mean aggregation)")
    print(f"  Edge features: NOT USED (intentional)")
    print(f"  Output directory: {output_dir}")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation}")
    print(f"  Effective batch: {batch_size * gradient_accumulation}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Hidden channels: {hidden_channels}")
    print(f"  Loss: BCEWithLogitsLoss (same as v2)")
    
    # Create configs (IDENTICAL to v2)
    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation,
        epochs=num_epochs
    )
    
    memory_config = MemoryConfig()
    
    # Create dataloaders (IDENTICAL to v2)
    print("\nLoading data...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        batch_size=batch_size,
        num_workers=0,
        max_nodes=max_nodes,
        max_edges=max_edges
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Get class counts
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    
    print(f"Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Create GraphSAGE model
    print("\nCreating GraphSAGE model...")
    model = create_sage_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        hidden_channels=hidden_channels,
        num_layers=3,
        dropout=0.2,
        aggr='mean'
    )
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    
    model = model.to(device)
    
    # Loss functions (IDENTICAL to v2 - standard BCE)
    criterion_mf = nn.BCEWithLogitsLoss()
    criterion_bp = nn.BCEWithLogitsLoss()
    criterion_cc = nn.BCEWithLogitsLoss()
    
    # Optimizer (IDENTICAL to v2)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=training_config.weight_decay
    )
    
    # Scheduler (IDENTICAL to v2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=training_config.scheduler_patience
    )
    
    # Mixed precision (IDENTICAL to v2)
    use_amp = use_amp and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None
    
    # Memory tracking
    memory_tracker = MemoryTracker(device)
    
    # Training state
    epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_metrics': [],
        'learning_rate': []
    }
    
    # Load checkpoint if resuming
    if resume_from and Path(resume_from).exists():
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']
        history = checkpoint['history']
        print(f"Resumed from epoch {epoch}")
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting GraphSAGE Training for {num_epochs} epochs")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    for ep in range(epoch, num_epochs):
        epoch = ep
        epoch_start = time.time()
        
        # ============= TRAINING =============
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(device)
                
                # Forward pass (NO edge features)
                if use_amp:
                    with autocast():
                        mf_logits, bp_logits, cc_logits = model(
                            batch.x, batch.edge_index, batch.batch
                        )
                        
                        loss_mf = criterion_mf(mf_logits, batch.y_mf)
                        loss_bp = criterion_bp(bp_logits, batch.y_bp)
                        loss_cc = criterion_cc(cc_logits, batch.y_cc)
                        
                        # Equal weighting (same as v2)
                        loss = (loss_mf + loss_bp + loss_cc) / 3
                        loss = loss / training_config.gradient_accumulation_steps
                    
                    scaler.scale(loss).backward()
                else:
                    mf_logits, bp_logits, cc_logits = model(
                        batch.x, batch.edge_index, batch.batch
                    )
                    
                    loss_mf = criterion_mf(mf_logits, batch.y_mf)
                    loss_bp = criterion_bp(bp_logits, batch.y_bp)
                    loss_cc = criterion_cc(cc_logits, batch.y_cc)
                    
                    # Equal weighting (same as v2)
                    loss = (loss_mf + loss_bp + loss_cc) / 3
                    loss = loss / training_config.gradient_accumulation_steps
                    
                    loss.backward()
                
                # Gradient accumulation step
                if (batch_idx + 1) % training_config.gradient_accumulation_steps == 0:
                    if use_amp:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip)
                        optimizer.step()
                    
                    optimizer.zero_grad()
                
                total_loss += loss.item() * training_config.gradient_accumulation_steps
                num_batches += 1
                
                # Update progress bar
                current_mem = memory_tracker.update()
                pbar.set_postfix({
                    'loss': f'{loss.item() * training_config.gradient_accumulation_steps:.4f}',
                    'mem': f'{current_mem:.2f}GB'
                })
                
                # Periodic cache clearing
                if memory_config.clear_cache_every > 0 and batch_idx % memory_config.clear_cache_every == 0:
                    memory_tracker.clear_cache()
                    
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    print(f"\n[OOM] Batch {batch_idx} skipped, clearing cache...")
                    memory_tracker.clear_cache()
                    optimizer.zero_grad()
                    continue
                else:
                    raise e
        
        train_loss = total_loss / max(num_batches, 1)
        
        # ============= VALIDATION =============
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        all_preds_mf, all_preds_bp, all_preds_cc = [], [], []
        all_labels_mf, all_labels_bp, all_labels_cc = [], [], []
        
        pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1} [Val]")
        
        with torch.no_grad():
            for batch in pbar:
                try:
                    batch = batch.to(device)
                    
                    mf_logits, bp_logits, cc_logits = model(
                        batch.x, batch.edge_index, batch.batch
                    )
                    
                    loss_mf = criterion_mf(mf_logits, batch.y_mf)
                    loss_bp = criterion_bp(bp_logits, batch.y_bp)
                    loss_cc = criterion_cc(cc_logits, batch.y_cc)
                    loss = (loss_mf + loss_bp + loss_cc) / 3
                    
                    val_loss += loss.item()
                    val_batches += 1
                    
                    # Collect predictions
                    all_preds_mf.append(torch.sigmoid(mf_logits).cpu().numpy())
                    all_preds_bp.append(torch.sigmoid(bp_logits).cpu().numpy())
                    all_preds_cc.append(torch.sigmoid(cc_logits).cpu().numpy())
                    
                    all_labels_mf.append(batch.y_mf.cpu().numpy())
                    all_labels_bp.append(batch.y_bp.cpu().numpy())
                    all_labels_cc.append(batch.y_cc.cpu().numpy())
                    
                    pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                    
                except RuntimeError as e:
                    if 'out of memory' in str(e).lower():
                        memory_tracker.clear_cache()
                        continue
                    raise e
        
        val_loss = val_loss / max(val_batches, 1)
        
        # Compute metrics
        preds_mf = np.concatenate(all_preds_mf, axis=0)
        preds_bp = np.concatenate(all_preds_bp, axis=0)
        preds_cc = np.concatenate(all_preds_cc, axis=0)
        
        labels_mf = np.concatenate(all_labels_mf, axis=0)
        labels_bp = np.concatenate(all_labels_bp, axis=0)
        labels_cc = np.concatenate(all_labels_cc, axis=0)
        
        metrics = {}
        
        for name, pred, label in [
            ('mf', preds_mf, labels_mf),
            ('bp', preds_bp, labels_bp),
            ('cc', preds_cc, labels_cc)
        ]:
            m = compute_metrics(label, pred)
            for k, v in m.items():
                metrics[f'{name}_{k}'] = v
            fmax, best_thresh = compute_fmax(label, pred)
            metrics[f'{name}_fmax'] = fmax
            metrics[f'{name}_best_thresh'] = best_thresh
        
        # Combined metrics
        all_preds = np.concatenate([preds_mf, preds_bp, preds_cc], axis=1)
        all_labels = np.concatenate([labels_mf, labels_bp, labels_cc], axis=1)
        combined = compute_metrics(all_labels, all_preds)
        metrics['combined_micro_f1'] = combined['micro_f1']
        metrics['combined_auprc'] = combined['micro_auprc']
        combined_fmax, combined_thresh = compute_fmax(all_labels, all_preds)
        metrics['combined_fmax'] = combined_fmax
        metrics['combined_best_thresh'] = combined_thresh
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Log
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(metrics)
        history['learning_rate'].append(current_lr)
        
        # Print results
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{num_epochs} | Time: {epoch_time:.1f}s | LR: {current_lr:.2e}")
        print(f"{'='*70}")
        print(f"  {'Metric':<12} {'Train':<10} {'Val':<10}")
        print(f"  {'-'*32}")
        print(f"  {'Loss':<12} {train_loss:<10.4f} {val_loss:<10.4f}")
        print()
        
        print(f"  {'Ontology':<8} {'Fmax':<8} {'AUPRC':<8} {'Thresh':<8}")
        print(f"  {'-'*40}")
        for ont in ['mf', 'bp', 'cc']:
            fmax = metrics.get(f'{ont}_fmax', 0)
            auprc = metrics.get(f'{ont}_micro_auprc', 0)
            thresh = metrics.get(f'{ont}_best_thresh', 0.5)
            print(f"  {ont.upper():<8} {fmax:<8.4f} {auprc:<8.4f} {thresh:<8.2f}")
        print(f"  {'-'*40}")
        print(f"  {'Combined':<8} {metrics['combined_fmax']:<8.4f} {metrics['combined_auprc']:<8.4f} {metrics.get('combined_best_thresh', 0.5):<8.2f}")
        
        mem_stats = memory_tracker.get_stats()
        print(f"\n  GPU Memory: {mem_stats['allocated_gb']:.2f}GB allocated, {mem_stats['peak_gb']:.2f}GB peak")
        
        # Check for improvement
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'history': history
        }
        
        if scaler:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_dir / 'latest.pt')
        
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'best.pt')
            print(f"  Saved best model (val_loss: {best_val_loss:.4f})")
        
        # Early stopping
        if patience_counter >= training_config.early_stopping_patience:
            print(f"\nEarly stopping after {epoch + 1} epochs")
            break
        
        memory_tracker.clear_cache()
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time / 60:.1f} minutes")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    # Save history
    with open(checkpoint_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.float32, np.float64)) else x)
    
    # ============= FINAL TEST EVALUATION =============
    print(f"\n{'='*70}")
    print("Final Evaluation on Test Set")
    print(f"{'='*70}")
    
    # Load best model
    checkpoint = torch.load(checkpoint_dir / 'best.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_preds_mf, test_preds_bp, test_preds_cc = [], [], []
    test_labels_mf, test_labels_bp, test_labels_cc = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            batch = batch.to(device)
            
            mf_logits, bp_logits, cc_logits = model(
                batch.x, batch.edge_index, batch.batch
            )
            
            test_preds_mf.append(torch.sigmoid(mf_logits).cpu().numpy())
            test_preds_bp.append(torch.sigmoid(bp_logits).cpu().numpy())
            test_preds_cc.append(torch.sigmoid(cc_logits).cpu().numpy())
            
            test_labels_mf.append(batch.y_mf.cpu().numpy())
            test_labels_bp.append(batch.y_bp.cpu().numpy())
            test_labels_cc.append(batch.y_cc.cpu().numpy())
    
    test_preds_mf = np.concatenate(test_preds_mf, axis=0)
    test_preds_bp = np.concatenate(test_preds_bp, axis=0)
    test_preds_cc = np.concatenate(test_preds_cc, axis=0)
    
    test_labels_mf = np.concatenate(test_labels_mf, axis=0)
    test_labels_bp = np.concatenate(test_labels_bp, axis=0)
    test_labels_cc = np.concatenate(test_labels_cc, axis=0)
    
    test_metrics = {}
    
    for name, pred, label in [
        ('mf', test_preds_mf, test_labels_mf),
        ('bp', test_preds_bp, test_labels_bp),
        ('cc', test_preds_cc, test_labels_cc)
    ]:
        m = compute_metrics(label, pred)
        for k, v in m.items():
            test_metrics[f'{name}_{k}'] = v
        fmax, best_thresh = compute_fmax(label, pred)
        test_metrics[f'{name}_fmax'] = fmax
        test_metrics[f'{name}_best_thresh'] = best_thresh
    
    test_all_preds = np.concatenate([test_preds_mf, test_preds_bp, test_preds_cc], axis=1)
    test_all_labels = np.concatenate([test_labels_mf, test_labels_bp, test_labels_cc], axis=1)
    test_combined = compute_metrics(test_all_labels, test_all_preds)
    test_metrics['combined_micro_f1'] = test_combined['micro_f1']
    test_metrics['combined_auprc'] = test_combined['micro_auprc']
    test_combined_fmax, test_combined_thresh = compute_fmax(test_all_labels, test_all_preds)
    test_metrics['combined_fmax'] = test_combined_fmax
    test_metrics['combined_best_thresh'] = test_combined_thresh
    
    # Print results
    print(f"\n{'='*70}")
    print("GraphSAGE TEST RESULTS")
    print(f"{'='*70}")
    print(f"\n  {'Ontology':<10} {'Fmax':<10} {'AUPRC':<10} {'Best Thresh':<12}")
    print(f"  {'-'*42}")
    print(f"  {'MF':<10} {test_metrics['mf_fmax']:<10.4f} {test_metrics['mf_micro_auprc']:<10.4f} {test_metrics['mf_best_thresh']:<12.2f}")
    print(f"  {'BP':<10} {test_metrics['bp_fmax']:<10.4f} {test_metrics['bp_micro_auprc']:<10.4f} {test_metrics['bp_best_thresh']:<12.2f}")
    print(f"  {'CC':<10} {test_metrics['cc_fmax']:<10.4f} {test_metrics['cc_micro_auprc']:<10.4f} {test_metrics['cc_best_thresh']:<12.2f}")
    print(f"  {'-'*42}")
    print(f"  {'Combined':<10} {test_metrics['combined_fmax']:<10.4f} {test_metrics['combined_auprc']:<10.4f} {test_metrics['combined_best_thresh']:<12.2f}")
    
    # Save test results
    with open(checkpoint_dir / 'test_results.json', 'w') as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else v 
                   for k, v in test_metrics.items()}, f, indent=2)
    
    # Save comparison report
    report_path = output_path / 'comparison_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("GraphSAGE vs GINEConv A/B Test Results\n")
        f.write("="*70 + "\n\n")
        f.write("GraphSAGE Results:\n")
        f.write(f"  MF  - Fmax: {test_metrics['mf_fmax']:.4f}, AUPRC: {test_metrics['mf_micro_auprc']:.4f}\n")
        f.write(f"  BP  - Fmax: {test_metrics['bp_fmax']:.4f}, AUPRC: {test_metrics['bp_micro_auprc']:.4f}\n")
        f.write(f"  CC  - Fmax: {test_metrics['cc_fmax']:.4f}, AUPRC: {test_metrics['cc_micro_auprc']:.4f}\n")
        f.write(f"  Combined - Fmax: {test_metrics['combined_fmax']:.4f}, AUPRC: {test_metrics['combined_auprc']:.4f}\n\n")
        f.write("Baseline (GINEConv v2) for Comparison:\n")
        f.write("  MF  - Fmax: 0.36\n")
        f.write("  BP  - Fmax: 0.27\n")
        f.write("  CC  - Fmax: 0.36\n")
        f.write("  Combined - Fmax: 0.30\n\n")
        f.write("Decision Rule:\n")
        f.write("  Keep GraphSAGE if MF or Combined Fmax improves by >= 0.02\n")
        f.write("  Otherwise discard and revert to GINEConv\n")
    
    print(f"\nResults saved to: {output_path}")
    
    return history, test_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train GraphSAGE model (A/B test vs GINEConv)')
    parser.add_argument('--graphs-dir', type=str, default='output/graphs',
                        help='Directory with preprocessed graphs')
    parser.add_argument('--annotation-file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation file')
    parser.add_argument('--output-dir', type=str, default='output_sage',
                        help='Output directory (default: output_sage)')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size (same as v2)')
    parser.add_argument('--hidden-channels', type=int, default=128,
                        help='Hidden layer dimension (same as v2)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs (same as v2)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (same as v2)')
    parser.add_argument('--grad-accum', type=int, default=8,
                        help='Gradient accumulation steps (same as v2)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--max-nodes', type=int, default=1000,
                        help='Maximum nodes per graph')
    parser.add_argument('--max-edges', type=int, default=20000,
                        help='Maximum edges per graph')
    parser.add_argument('--use-amp', action='store_true',
                        help='Use mixed precision')
    
    args = parser.parse_args()
    
    train_sage_model(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        gradient_accumulation=args.grad_accum,
        resume_from=args.resume,
        max_nodes=args.max_nodes,
        max_edges=args.max_edges,
        use_amp=args.use_amp
    )
