"""
Training Script for v8 (Controlled GAT Ablation) - Optimized

v8 tests whether attention-based message passing provides additional benefit
on top of explicit geometric edge features through a CONTROLLED ABLATION.

SINGLE MODIFICATION FROM v7:
- Replace ONLY the middle layer (layer 2) with GATConv
- Architecture: GINEConv → GATConv → GINEConv

This script uses v7 graphs with 6-dimensional edge features.

OPTIMIZATIONS FOR SPEED (v9-inspired):
=====================================
✓ Batch size: 4 → 48 (reduced gradient accumulation)
✓ Scheduler: ReduceLROnPlateau → OneCycleLR (faster convergence)
✓ AMP enabled (mixed precision for ~2x speed)
✓ num_workers configurable (default 0 for Windows)
✓ Epochs: 50-75 recommended (OneCycleLR converges faster)

Architecture (unchanged):
- Hidden channels: 128
- Dropout: 0.2
- Embed dim: 64
- GAT heads: 4
- Early stopping patience: 20

Usage:
    python train_v8.py --graphs-dir graphs_all --batch-size 48 --epochs 75 --num-workers 0
    python train_v8.py --compare  # Compare with v7/v6/v2 results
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
import torch.amp
from torch_geometric.loader import DataLoader
from tqdm import tqdm

try:
    import pynvml  # type: ignore
    _PYNVML_AVAILABLE = True
except Exception:
    pynvml = None
    _PYNVML_AVAILABLE = False

from config import TrainingConfig, MemoryConfig
from dataset import get_dataloaders, ProteinGODataset
from model_v8 import (
    ProteinGNNv8, 
    create_v8_model, 
    count_parameters, 
    count_embedding_parameters,
    count_edge_encoder_parameters,
    count_gat_parameters,
    count_gine_parameters,
    analyze_learned_embeddings,
    AMINO_ACIDS,
    V8_RAW_EDGE_DIM,
    V8_GAT_HEADS
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """Compute multi-label classification metrics."""
    y_binary = (y_pred >= threshold).astype(np.float32)
    
    tp = np.sum(y_true * y_binary)
    fp = np.sum((1 - y_true) * y_binary)
    fn = np.sum(y_true * (1 - y_binary))
    
    micro_precision = tp / (tp + fp + 1e-8)
    micro_recall = tp / (tp + fn + 1e-8)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8)
    
    from sklearn.metrics import average_precision_score
    
    try:
        valid_classes = np.sum(y_true, axis=0) > 0
        if valid_classes.sum() > 0:
            auprc = average_precision_score(
                y_true[:, valid_classes],
                y_pred[:, valid_classes],
                average='micro'
            )
        else:
            auprc = 0.0
    except Exception:
        auprc = 0.0
    
    return {
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1,
        'micro_auprc': auprc
    }


def compute_fmax(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """Compute Fmax with global threshold (for reference)."""
    best_f1 = 0.0
    best_threshold = 0.5
    
    for threshold in np.arange(0.01, 0.95, 0.02):
        y_binary = (y_pred >= threshold).astype(np.float32)
        
        tp = np.sum(y_true * y_binary)
        fp = np.sum((1 - y_true) * y_binary)
        fn = np.sum(y_true * (1 - y_binary))
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_f1, best_threshold


def compute_fmax_perclass(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Tuple[float, np.ndarray, float, float]:
    """
    Per-class threshold optimization then protein-centric Fmax.
    
    Instead of one global threshold, find optimal threshold per class,
    then evaluate protein-centric Fmax. Better for imbalanced datasets.
    
    Returns:
        (fmax, per_class_thresholds, precision, recall)
    """
    n_classes = y_pred.shape[1]
    
    # Step 1: find optimal threshold per class
    thresholds = np.ones(n_classes) * 0.5
    
    for c in range(n_classes):
        pos_mask = y_true[:, c] == 1
        if pos_mask.sum() == 0:
            continue
        
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.95, 0.05):
            pred_c = (y_pred[:, c] >= t).astype(float)
            tp = (pred_c * y_true[:, c]).sum()
            fp = (pred_c * (1 - y_true[:, c])).sum()
            fn = ((1 - pred_c) * y_true[:, c]).sum()
            
            if tp > 0:
                p = tp / (tp + fp)
                r = tp / (tp + fn)
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
                if f1 > best_f1:
                    best_f1, best_t = f1, t
        
        thresholds[c] = best_t
    
    # Step 2: protein-centric Fmax using per-class thresholds
    bpred = (y_pred >= thresholds[np.newaxis, :]).astype(float)
    precs, recs = [], []
    
    for i in range(len(y_pred)):
        pp = bpred[i].sum()
        tp_cnt = y_true[i].sum()
        
        if pp > 0 and tp_cnt > 0:
            tp = (bpred[i] * y_true[i]).sum()
            precs.append(tp / pp)
            recs.append(tp / tp_cnt)
        elif tp_cnt > 0:
            precs.append(0.0)
            recs.append(0.0)
    
    if precs:
        ap, ar = np.mean(precs), np.mean(recs)
        fmax = 2 * ap * ar / (ap + ar) if (ap + ar) > 0 else 0.0
    else:
        fmax, ap, ar = 0.0, 0.0, 0.0
    
    return fmax, thresholds, ap, ar


class MemoryTracker:
    """Track GPU memory usage."""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.peak_memory = 0
    
    def update(self):
        if self.device.type == 'cuda':
            current = torch.cuda.max_memory_allocated(self.device) / (1024**3)
            self.peak_memory = max(self.peak_memory, current)
            return current
        return 0

    def reset_peak(self):
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_memory = 0
    
    def clear_cache(self):
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
    
    def get_stats(self) -> Dict[str, float]:
        if self.device.type != 'cuda':
            return {'allocated_gb': 0, 'reserved_gb': 0, 'peak_gb': 0}
        
        return {
            'allocated_gb': torch.cuda.memory_allocated(self.device) / (1024**3),
            'reserved_gb': torch.cuda.memory_reserved(self.device) / (1024**3),
            'peak_gb': self.peak_memory
        }


class GPUStats:
    """Track GPU utilization and memory via NVML (optional)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.enabled = False
        self.handle = None

        if self.device.type == 'cuda' and _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                index = torch.cuda.current_device()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                self.enabled = True
            except Exception:
                self.enabled = False
                self.handle = None

    def get_stats(self) -> Dict[str, float]:
        if not self.enabled:
            return {
                'gpu_util_percent': -1.0,
                'mem_util_percent': -1.0,
                'mem_used_gb': -1.0,
                'mem_total_gb': -1.0,
                'temperature_c': -1.0,
                'power_w': -1.0
            }

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)

            return {
                'gpu_util_percent': float(util.gpu),
                'mem_util_percent': float(util.memory),
                'mem_used_gb': float(mem.used) / (1024**3),
                'mem_total_gb': float(mem.total) / (1024**3),
                'temperature_c': float(temp),
                'power_w': float(power_mw) / 1000.0
            }
        except Exception:
            return {
                'gpu_util_percent': -1.0,
                'mem_util_percent': -1.0,
                'mem_used_gb': -1.0,
                'mem_total_gb': -1.0,
                'temperature_c': -1.0,
                'power_w': -1.0
            }


class TrainerV8:
    """
    Trainer for v8 model (Controlled GAT Ablation).
    
    Training protocol is IDENTICAL to v7.
    
    Key difference from v7:
    - Middle layer uses GATConv instead of GINEConv
    - GAT does NOT use edge features (tests learned attention)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        checkpoint_dir: str = 'checkpoints',
        use_edge_features: bool = True,
        embedding_l2_lambda: float = 0.0
    ):
        self.config = config
        self.memory_config = memory_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        
        # Model
        self.model = model.to(self.device)
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"  - Embedding parameters: {count_embedding_parameters(self.model):,}")
        print(f"  - Edge encoder parameters: {count_edge_encoder_parameters(self.model):,}")
        print(f"  - GINEConv parameters (L1+L3): {count_gine_parameters(self.model):,}")
        print(f"  - GATConv parameters (L2): {count_gat_parameters(self.model):,}")
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions - PLAIN BCE (IDENTICAL to v7)
        self.criterion_mf = nn.BCEWithLogitsLoss()
        self.criterion_bp = nn.BCEWithLogitsLoss()
        self.criterion_cc = nn.BCEWithLogitsLoss()
        
        # Embedding L2 regularization
        self.embedding_l2_lambda = embedding_l2_lambda
        
        # Optimizer (IDENTICAL to v7)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler (OneCycleLR for faster convergence)
        self.scaler = torch.amp.GradScaler('cuda')  # AMP support
        num_steps = len(train_loader) * config.epochs
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=0.001,
            total_steps=num_steps,
            pct_start=0.3,
            anneal_strategy='cos',
            cycle_momentum=True,
            base_momentum=0.85,
            max_momentum=0.95,
            div_factor=10.0,
            final_div_factor=1e4
        )
        
        # Memory tracking
        self.memory_tracker = MemoryTracker(self.device)
        self.gpu_stats = GPUStats(self.device)
        
        # Edge features flag
        self.use_edge_features = use_edge_features
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_fmax = 0.0  # Primary metric for model selection
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_fmax_perclass': [],  # Track per-class Fmax
            'val_fmax_global': [],    # Track global Fmax for reference
            'val_metrics': [],
            'learning_rate': [],
            'embedding_stats': [],
            'gpu_stats': []
        }
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch with AMP."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        accum_steps = self.config.gradient_accumulation_steps
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device)
                
                # Get edge features (6-dim from v7 graphs)
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                # Forward pass with AMP
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    if self.use_edge_features and edge_attr is not None:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch, edge_attr
                        )
                    else:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch
                        )
                    
                    # Compute losses
                    loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                    loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                    loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                    
                    loss = (loss_mf + loss_bp + loss_cc) / 3.0
                    
                    # Optional embedding L2 regularization
                    if self.embedding_l2_lambda > 0:
                        emb_l2 = self.model.get_embedding_regularization_loss()
                        loss = loss + self.embedding_l2_lambda * emb_l2
                    
                    # Gradient accumulation
                    loss = loss / accum_steps
                
                # Backward with scaler
                self.scaler.scale(loss).backward()
                
                total_loss += loss.item() * accum_steps
                num_batches += 1
                
                # Optimizer step
                if (batch_idx + 1) % accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.scheduler.step()  # OneCycleLR steps every batch

                # Update peak memory tracking
                self.memory_tracker.update()
                
                pbar.set_postfix({
                    'loss': total_loss / num_batches,
                    'lr': self.optimizer.param_groups[0]['lr']
                })
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"\nOOM at batch {batch_idx}, skipping...")
                    self.memory_tracker.clear_cache()
                    self.optimizer.zero_grad()
                    self.scaler.update()  # Reset scaler after OOM
                    continue
                raise
        
        # Final optimizer step
        if num_batches % accum_steps != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        
        avg_loss = total_loss / max(num_batches, 1)
        
        with torch.no_grad():
            emb_l2 = self.model.get_embedding_regularization_loss().item()
        
        return avg_loss, emb_l2
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, float]]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []
        
        for batch in tqdm(self.val_loader, desc=f"Epoch {self.epoch + 1} [Val]"):
            try:
                batch = batch.to(self.device)
                
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                if self.use_edge_features and edge_attr is not None:
                    mf_logits, bp_logits, cc_logits = self.model(
                        batch.x, batch.edge_index, batch.batch, edge_attr
                    )
                else:
                    mf_logits, bp_logits, cc_logits = self.model(
                        batch.x, batch.edge_index, batch.batch
                    )
                
                # Losses
                loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                
                loss = (loss_mf + loss_bp + loss_cc) / 3.0
                total_loss += loss.item()
                num_batches += 1
                
                # Collect predictions
                all_mf_preds.append(torch.sigmoid(mf_logits).cpu().numpy())
                all_bp_preds.append(torch.sigmoid(bp_logits).cpu().numpy())
                all_cc_preds.append(torch.sigmoid(cc_logits).cpu().numpy())
                
                all_mf_labels.append(batch.y_mf.cpu().numpy())
                all_bp_labels.append(batch.y_bp.cpu().numpy())
                all_cc_labels.append(batch.y_cc.cpu().numpy())

                # Update peak memory tracking
                self.memory_tracker.update()
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    self.memory_tracker.clear_cache()
                    continue
                raise
        
        avg_loss = total_loss / max(num_batches, 1)
        
        # Compute metrics
        mf_preds = np.concatenate(all_mf_preds, axis=0)
        bp_preds = np.concatenate(all_bp_preds, axis=0)
        cc_preds = np.concatenate(all_cc_preds, axis=0)
        
        mf_labels = np.concatenate(all_mf_labels, axis=0)
        bp_labels = np.concatenate(all_bp_labels, axis=0)
        cc_labels = np.concatenate(all_cc_labels, axis=0)
        
        mf_metrics = compute_metrics(mf_labels, mf_preds)
        bp_metrics = compute_metrics(bp_labels, bp_preds)
        cc_metrics = compute_metrics(cc_labels, cc_preds)
        
        # Add global Fmax (for reference)
        mf_metrics['fmax_global'], _ = compute_fmax(mf_labels, mf_preds)
        bp_metrics['fmax_global'], _ = compute_fmax(bp_labels, bp_preds)
        cc_metrics['fmax_global'], _ = compute_fmax(cc_labels, cc_preds)
        
        # Add per-class Fmax (primary metric)
        mf_metrics['fmax_perclass'], _, _, _ = compute_fmax_perclass(mf_labels, mf_preds)
        bp_metrics['fmax_perclass'], _, _, _ = compute_fmax_perclass(bp_labels, bp_preds)
        cc_metrics['fmax_perclass'], _, _, _ = compute_fmax_perclass(cc_labels, cc_preds)
        
        # Combined per-class Fmax for model selection
        combined_fmax_pc = (mf_metrics['fmax_perclass'] + bp_metrics['fmax_perclass'] + cc_metrics['fmax_perclass']) / 3.0
        combined_fmax_global = (mf_metrics['fmax_global'] + bp_metrics['fmax_global'] + cc_metrics['fmax_global']) / 3.0
        
        return avg_loss, mf_metrics, bp_metrics, cc_metrics, combined_fmax_pc, combined_fmax_global
    
    def save_checkpoint(self, is_best: bool = False, extra_info: dict = None):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_fmax': self.best_val_fmax,
            'history': self.history,
            'model_config': self.model.config,
            'training_config': {
                'learning_rate': self.config.learning_rate,
                'weight_decay': self.config.weight_decay,
                'batch_size': self.config.batch_size,
                'gradient_accumulation': self.config.gradient_accumulation_steps
            }
        }
        
        if extra_info:
            checkpoint.update(extra_info)
        
        # Save latest
        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')
        
        # Save best
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / 'best.pt')
            print(f"  → Saved best model (Fmax_pc: {self.best_val_fmax:.4f})")
        
        # Save history
        with open(self.checkpoint_dir / 'history.json', 'w') as f:
            json_history = {}
            for key, value in self.history.items():
                if isinstance(value, list):
                    json_history[key] = [
                        float(v) if isinstance(v, (np.floating, float)) else v 
                        for v in value
                    ]
                else:
                    json_history[key] = value
            json.dump(json_history, f, indent=2, default=str)
    
    def load_checkpoint(self, checkpoint_path: str, num_epochs: int = None):
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            num_epochs: Total epochs to train (if different from original, reinitialize scheduler)
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_val_fmax = checkpoint.get('best_val_fmax', 0.0)
        self.history = checkpoint.get('history', self.history)
        
        # Ensure all required history keys exist (backward compatibility)
        required_keys = ['train_loss', 'val_loss', 'val_fmax_perclass', 'val_fmax_global', 
                        'val_metrics', 'learning_rate', 'embedding_stats', 'gpu_stats']
        for key in required_keys:
            if key not in self.history:
                self.history[key] = []
        
        # Reinitialize scheduler for remaining epochs (OneCycleLR doesn't support resume well)
        if num_epochs is not None and num_epochs > self.epoch:
            remaining_epochs = num_epochs - self.epoch
            num_steps = len(self.train_loader) * remaining_epochs
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=0.001,
                total_steps=num_steps,
                pct_start=0.3,
                anneal_strategy='cos',
                cycle_momentum=True,
                base_momentum=0.85,
                max_momentum=0.95,
                div_factor=10.0,
                final_div_factor=1e4
            )
            print(f"Loaded checkpoint from epoch {self.epoch}")
            print(f"Reinitialized scheduler for {remaining_epochs} remaining epochs ({num_steps} steps)")
        else:
            # Load scheduler state only if not changing epoch count
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int):
        """Full training loop."""
        print(f"\n{'='*60}")
        print("Starting v8 Training (Controlled GAT Ablation)")
        print(f"{'='*60}")
        print(f"  Architecture: GINE → GAT → GINE (hybrid)")
        print(f"  GAT Heads: {V8_GAT_HEADS}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Edge feature dim (raw): {V8_RAW_EDGE_DIM}")
        print(f"  Early stopping patience: {self.config.early_stopping_patience}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            # Reset per-epoch memory peak tracking
            self.memory_tracker.reset_peak()
            
            # Train
            train_loss, emb_l2 = self.train_epoch()
            
            # Validate
            val_loss, mf_metrics, bp_metrics, cc_metrics, val_fmax_pc, val_fmax_global = self.validate()
            
            # Note: scheduler steps every batch in OneCycleLR (handled in train_epoch)
            
            # Analyze embeddings periodically
            if (epoch + 1) % 5 == 0 or epoch == 0:
                emb_stats = analyze_learned_embeddings(self.model)
            else:
                emb_stats = {'avg_similarity': 0}
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_fmax_perclass'].append(val_fmax_pc)
            self.history['val_fmax_global'].append(val_fmax_global)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.history['val_metrics'].append({
                'mf': mf_metrics,
                'bp': bp_metrics,
                'cc': cc_metrics
            })
            self.history['embedding_stats'].append({
                'l2_norm': emb_l2,
                'avg_similarity': emb_stats.get('avg_similarity', 0)
            })

            memory_stats = self.memory_tracker.get_stats()
            gpu_stats = self.gpu_stats.get_stats()
            self.history['gpu_stats'].append({
                'memory': memory_stats,
                'utilization': gpu_stats
            })
            
            # Check for improvement (use per-class Fmax as primary metric)
            is_best = val_fmax_pc > self.best_val_fmax
            if is_best:
                self.best_val_fmax = val_fmax_pc
                self.best_val_loss = val_loss  # Keep for reference
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Logging
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Fmax (per-class): {val_fmax_pc:.4f} {'★ BEST' if is_best else ''}")
            print(f"  Val Fmax (global):    {val_fmax_global:.4f}")
            print(f"  Embedding L2: {emb_l2:.4f}")
            print(f"  --- Per-Class Fmax ---")
            print(f"  MF: {mf_metrics['fmax_perclass']:.4f}  BP: {bp_metrics['fmax_perclass']:.4f}  CC: {cc_metrics['fmax_perclass']:.4f}")
            print(f"  --- Global Fmax (reference) ---")
            print(f"  MF: {mf_metrics['fmax_global']:.4f}  BP: {bp_metrics['fmax_global']:.4f}  CC: {cc_metrics['fmax_global']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Patience: {self.patience_counter}/{self.config.early_stopping_patience}")

            if memory_stats['peak_gb'] > 0:
                print(
                    f"  VRAM (GB) - alloc: {memory_stats['allocated_gb']:.2f}, "
                    f"reserved: {memory_stats['reserved_gb']:.2f}, "
                    f"peak: {memory_stats['peak_gb']:.2f}"
                )

            if gpu_stats['gpu_util_percent'] >= 0:
                print(
                    f"  GPU Util: {gpu_stats['gpu_util_percent']:.0f}% | "
                    f"Mem Util: {gpu_stats['mem_util_percent']:.0f}% | "
                    f"VRAM Used: {gpu_stats['mem_used_gb']:.2f}/{gpu_stats['mem_total_gb']:.2f} GB | "
                    f"Temp: {gpu_stats['temperature_c']:.0f}°C | "
                    f"Power: {gpu_stats['power_w']:.0f} W"
                )
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
            
            # Memory management
            self.memory_tracker.clear_cache()
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time/60:.1f} minutes")
        print(f"Best validation per-class Fmax: {self.best_val_fmax:.4f}")
        print(f"Best validation loss (reference): {self.best_val_loss:.4f}")
        print(f"{'='*60}")
        
        return self.history
    
    @torch.no_grad()
    def test(self, test_loader: DataLoader) -> Dict:
        """Evaluate on test set."""
        self.model.eval()
        
        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []
        
        for batch in tqdm(test_loader, desc="Testing"):
            batch = batch.to(self.device)
            
            edge_attr = getattr(batch, 'edge_attr', None)
            if edge_attr is not None and self.use_edge_features:
                edge_attr = edge_attr.to(self.device)
            
            if self.use_edge_features and edge_attr is not None:
                mf_logits, bp_logits, cc_logits = self.model(
                    batch.x, batch.edge_index, batch.batch, edge_attr
                )
            else:
                mf_logits, bp_logits, cc_logits = self.model(
                    batch.x, batch.edge_index, batch.batch
                )
            
            all_mf_preds.append(torch.sigmoid(mf_logits).cpu().numpy())
            all_bp_preds.append(torch.sigmoid(bp_logits).cpu().numpy())
            all_cc_preds.append(torch.sigmoid(cc_logits).cpu().numpy())
            
            all_mf_labels.append(batch.y_mf.cpu().numpy())
            all_bp_labels.append(batch.y_bp.cpu().numpy())
            all_cc_labels.append(batch.y_cc.cpu().numpy())
        
        # Compute final metrics
        mf_preds = np.concatenate(all_mf_preds, axis=0)
        bp_preds = np.concatenate(all_bp_preds, axis=0)
        cc_preds = np.concatenate(all_cc_preds, axis=0)
        
        mf_labels = np.concatenate(all_mf_labels, axis=0)
        bp_labels = np.concatenate(all_bp_labels, axis=0)
        cc_labels = np.concatenate(all_cc_labels, axis=0)
        
        # Metrics per ontology
        mf_metrics = compute_metrics(mf_labels, mf_preds)
        bp_metrics = compute_metrics(bp_labels, bp_preds)
        cc_metrics = compute_metrics(cc_labels, cc_preds)
        
        # Fmax
        mf_metrics['fmax'], mf_metrics['best_threshold'] = compute_fmax(mf_labels, mf_preds)
        bp_metrics['fmax'], bp_metrics['best_threshold'] = compute_fmax(bp_labels, bp_preds)
        cc_metrics['fmax'], cc_metrics['best_threshold'] = compute_fmax(cc_labels, cc_preds)
        
        # Combined metrics
        all_preds = np.concatenate([mf_preds, bp_preds, cc_preds], axis=1)
        all_labels = np.concatenate([mf_labels, bp_labels, cc_labels], axis=1)
        combined_metrics = compute_metrics(all_labels, all_preds)
        combined_metrics['fmax'], _ = compute_fmax(all_labels, all_preds)
        
        # Analyze final embeddings
        emb_stats = analyze_learned_embeddings(self.model)
        
        results = {
            'mf': mf_metrics,
            'bp': bp_metrics,
            'cc': cc_metrics,
            'combined': combined_metrics,
            'embedding_analysis': emb_stats,
            'model_version': 'v8',
            'architecture': 'GINE-GAT-GINE',
            'gat_heads': V8_GAT_HEADS,
            'edge_feature_dim': V8_RAW_EDGE_DIM
        }
        
        # Print results
        print(f"\n{'='*60}")
        print("TEST RESULTS (v8 - Controlled GAT Ablation)")
        print(f"{'='*60}")
        print(f"Architecture: GINE → GAT → GINE (hybrid)")
        print(f"GAT Heads: {V8_GAT_HEADS}")
        print(f"MF - Fmax: {mf_metrics['fmax']:.4f}, AUPRC: {mf_metrics['micro_auprc']:.4f}")
        print(f"BP - Fmax: {bp_metrics['fmax']:.4f}, AUPRC: {bp_metrics['micro_auprc']:.4f}")
        print(f"CC - Fmax: {cc_metrics['fmax']:.4f}, AUPRC: {cc_metrics['micro_auprc']:.4f}")
        print(f"Combined - Fmax: {combined_metrics['fmax']:.4f}")
        print(f"\nEdge Features: {V8_RAW_EDGE_DIM}-dim (distance + direction + angles)")
        print(f"Embedding L2 Norm: {emb_stats['l2_norm']:.4f}")
        print(f"{'='*60}")
        
        return results


def compare_with_baselines(
    v8_results_path: str,
    v7_results_path: str = 'output_v7/checkpoints/test_results.json',
    v6_results_path: str = 'output_v6/checkpoints/test_results.json',
    v2_results_path: str = 'output/checkpoints/test_results.json'
):
    """
    Compare v8 results with v7, v6, and v2 baselines.
    """
    print(f"\n{'='*60}")
    print("COMPARISON: v8 (GAT Ablation) vs Baselines")
    print(f"{'='*60}")
    
    # Load results
    with open(v8_results_path, 'r') as f:
        v8_results = json.load(f)
    
    v7_results = None
    v6_results = None
    v2_results = None
    
    if Path(v7_results_path).exists():
        with open(v7_results_path, 'r') as f:
            v7_results = json.load(f)
    
    if Path(v6_results_path).exists():
        with open(v6_results_path, 'r') as f:
            v6_results = json.load(f)
    
    if Path(v2_results_path).exists():
        with open(v2_results_path, 'r') as f:
            v2_results = json.load(f)
    
    # Build comparison table
    comparison = {
        'v8': {},
        'v7': {},
        'v6': {},
        'v2': {},
        'v8_vs_v7': {},
        'v8_vs_v6': {},
        'v8_vs_v2': {}
    }
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        v8_fmax = v8_results.get(ont, {}).get('fmax', 0)
        v7_fmax = v7_results.get(ont, {}).get('fmax', 0) if v7_results else 0
        v6_fmax = v6_results.get(ont, {}).get('fmax', 0) if v6_results else 0
        v2_fmax = v2_results.get(ont, {}).get('fmax', 0) if v2_results else 0
        
        # Ensure values are numeric
        v8_fmax = float(v8_fmax) if v8_fmax else 0
        v7_fmax = float(v7_fmax) if v7_fmax else 0
        v6_fmax = float(v6_fmax) if v6_fmax else 0
        v2_fmax = float(v2_fmax) if v2_fmax else 0
        
        comparison['v8'][ont] = v8_fmax
        comparison['v7'][ont] = v7_fmax
        comparison['v6'][ont] = v6_fmax
        comparison['v2'][ont] = v2_fmax
        comparison['v8_vs_v7'][ont] = v8_fmax - v7_fmax if v7_results else None
        comparison['v8_vs_v6'][ont] = v8_fmax - v6_fmax if v6_results else None
        comparison['v8_vs_v2'][ont] = v8_fmax - v2_fmax if v2_results else None
    
    # Print comparison
    print("\n                 v2 (Baseline)   v6 (Learned)    v7 (Geometry)   v8 (GAT)    Δ vs v7")
    print("-" * 95)
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        ont_name = ont.upper() if ont != 'combined' else 'Combined'
        v2_f = comparison['v2'].get(ont, 0)
        v6_f = comparison['v6'].get(ont, 0)
        v7_f = comparison['v7'].get(ont, 0)
        v8_f = comparison['v8'].get(ont, 0)
        
        delta_v7 = comparison['v8_vs_v7'].get(ont)
        delta_v7_str = f"{delta_v7:+.4f}" if delta_v7 is not None else "N/A"
        status = "✓" if delta_v7 and delta_v7 > 0 else "✗" if delta_v7 and delta_v7 < 0 else "="
        
        print(f"{ont_name:12} Fmax: {v2_f:.4f}         {v6_f:.4f}          {v7_f:.4f}        {v8_f:.4f}     {delta_v7_str} {status}")
    
    print(f"\n{'='*60}")
    
    # Determine recommendation
    avg_delta = sum(
        comparison['v8_vs_v7'].get(ont, 0) or 0 
        for ont in ['mf', 'bp', 'cc']
    ) / 3
    
    if avg_delta > 0.01:
        recommendation = "v8 (GAT Ablation) shows IMPROVEMENT over v7 - attention helps!"
    elif avg_delta > -0.01:
        recommendation = "v8 (GAT Ablation) shows NO SIGNIFICANT CHANGE vs v7 - attention neutral."
    else:
        recommendation = "v8 (GAT Ablation) shows DEGRADATION vs v7 - attention hurts performance."
    
    print(f"\nRecommendation: {recommendation}")
    print(f"Average Fmax delta vs v7: {avg_delta:+.4f}")
    
    comparison['recommendation'] = recommendation
    comparison['avg_delta_vs_v7'] = avg_delta
    
    return comparison


def main():
    """Main training entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='v8 Training - Controlled GAT Ablation (Optimized)')
    parser.add_argument('--graphs-dir', type=str, default='graphs_all',
                        help='Directory with graph files')
    parser.add_argument('--checkpoint-dir', type=str, default='output_all/checkpoints_1',
                        help='Directory to save checkpoints')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs)')
    parser.add_argument('--batch-size', type=int, default=48, help='Batch size (default 48 for speed)')
    parser.add_argument('--embed-dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers (0 for Windows)')
    parser.add_argument('--compare', action='store_true', help='Compare with baselines')
    parser.add_argument('--test-only', action='store_true', help='Only run test')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint dir')
    
    args = parser.parse_args()
    
    if args.compare:
        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        if results_path.exists():
            compare_with_baselines(str(results_path))
        else:
            print(f"Error: Test results not found at {results_path}")
        return
    
    # Create configs (optimized for speed)
    # OneCycleLR auto-adjusts LR, so starting point doesn't matter much
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=0.001,  # Will be swept by OneCycleLR
        weight_decay=0.01,
        epochs=args.epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=1  # No accumulation needed with larger batches
    )
    
    memory_config = MemoryConfig(
        max_batch_memory_mb=2000.0,
        clear_cache_every=50
    )
    
    # Get dataloaders
    print("Creating data loaders...")
    num_workers = args.num_workers if hasattr(args, 'num_workers') else 0
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        batch_size=args.batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        num_workers=num_workers,
        seed=42
    )
    
    print(f"  Train: {len(train_loader.dataset)} samples")
    print(f"  Val: {len(val_loader.dataset)} samples")
    print(f"  Test: {len(test_loader.dataset)} samples")
    
    # Create v8 model
    model = create_v8_model(
        num_mf=train_dataset.num_mf,
        num_bp=train_dataset.num_bp,
        num_cc=train_dataset.num_cc,
        embed_dim=args.embed_dim,
        hidden_channels=128,
        edge_dim=32,
        raw_edge_dim=V8_RAW_EDGE_DIM,
        dropout=0.2,
        embedding_dropout=0.1,
        gat_heads=V8_GAT_HEADS
    )
    
    # Create trainer
    trainer = TrainerV8(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=args.checkpoint_dir,
        use_edge_features=True
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        latest_ck = Path(args.resume) / 'latest.pt'
        if latest_ck.exists():
            print(f"Resuming from {latest_ck}")
            trainer.load_checkpoint(str(latest_ck), num_epochs=args.epochs)
        else:
            best_path = Path(args.resume) / 'best.pt'
            if best_path.exists():
                print(f"Resuming from {best_path}")
                trainer.load_checkpoint(str(best_path), num_epochs=args.epochs)
    
    if args.test_only:
        # Load best model and test
        best_path = Path(args.checkpoint_dir) / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))
        
        test_results = trainer.test(test_loader)
        
        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        print(f"\nTest results saved to: {results_path}")
    else:
        # Train
        trainer.train(num_epochs=args.epochs)
        
        # Test with best model
        print("\nLoading best model for testing...")
        best_path = Path(args.checkpoint_dir) / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))
        
        test_results = trainer.test(test_loader)
        
        # Save test results
        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        print(f"\nTest results saved to: {results_path}")
        
        # Save embeddings
        embeddings = model.get_learned_embeddings()
        embeddings_path = Path(args.checkpoint_dir) / 'learned_embeddings.pt'
        torch.save(embeddings, embeddings_path)
        print(f"Embeddings saved to: {embeddings_path}")


if __name__ == '__main__':
    main()
