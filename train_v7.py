"""
Training Script for v7 (Vector Geometric Edge Features)

v7 builds on v6's learnable residue embeddings by adding:
- Edge direction vectors (3-dim unit vectors)
- Local angle statistics (mean/std at each node)

This script uses v7 graphs with 6-dimensional edge features.

ABSOLUTE CONSTRAINTS:
====================
❌ NO hyperparameter changes (except edge-feature-specific)
❌ NO architecture changes beyond edge encoder
❌ NO loss function changes
❌ NO training protocol changes

All training hyperparameters MUST match v6:
- Batch size: 4
- Gradient accumulation: 8
- Effective batch: 32
- Learning rate: 0.001
- Epochs: 100
- Early stopping patience: 10
- Hidden channels: 128
- Dropout: 0.2
- Embed dim: 64

NEW v7-specific:
- Raw edge dim: 6 (vs 1 in v6)
- Encoded edge dim: 32 (same output)

Usage:
    python train_v7.py --graphs-dir output_v7/graphs_v7 --checkpoint-dir output_v7/checkpoints
    python train_v7.py --compare  # Compare with v6/v2 results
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

from config import TrainingConfig, MemoryConfig
from dataset import get_dataloaders, ProteinGODataset
from model_v7 import (
    ProteinGNNv7, 
    create_v7_model, 
    count_parameters, 
    count_embedding_parameters,
    count_edge_encoder_parameters,
    analyze_learned_embeddings,
    AMINO_ACIDS,
    V7_RAW_EDGE_DIM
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
    """Compute Fmax across thresholds."""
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


class TrainerV7:
    """
    Trainer for v7 model (Vector Geometric Edge Features).
    
    Training protocol is IDENTICAL to v6.
    
    Key difference:
    - Uses 6-dim edge features (vs 1-dim in v6)
    - Edge encoder handles direction vectors and angles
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
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions - PLAIN BCE
        self.criterion_mf = nn.BCEWithLogitsLoss()
        self.criterion_bp = nn.BCEWithLogitsLoss()
        self.criterion_cc = nn.BCEWithLogitsLoss()
        
        # Embedding L2 regularization
        self.embedding_l2_lambda = embedding_l2_lambda
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=config.scheduler_patience
        )
        
        # Memory tracking
        self.memory_tracker = MemoryTracker(self.device)
        
        # Edge features flag
        self.use_edge_features = use_edge_features
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_metrics': [],
            'learning_rate': [],
            'embedding_stats': []
        }
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        accum_steps = self.config.gradient_accumulation_steps
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device)
                
                # Get v7 edge features (6-dim)
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                # Forward pass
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
                loss.backward()
                
                total_loss += loss.item() * accum_steps
                num_batches += 1
                
                # Optimizer step
                if (batch_idx + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                
                pbar.set_postfix({
                    'loss': total_loss / num_batches,
                    'lr': self.optimizer.param_groups[0]['lr']
                })
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"\nOOM at batch {batch_idx}, skipping...")
                    self.memory_tracker.clear_cache()
                    self.optimizer.zero_grad()
                    continue
                raise
        
        # Final optimizer step
        if num_batches % accum_steps != 0:
            self.optimizer.step()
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
        
        # Add Fmax
        mf_metrics['fmax'], _ = compute_fmax(mf_labels, mf_preds)
        bp_metrics['fmax'], _ = compute_fmax(bp_labels, bp_preds)
        cc_metrics['fmax'], _ = compute_fmax(cc_labels, cc_preds)
        
        return avg_loss, mf_metrics, bp_metrics, cc_metrics
    
    def save_checkpoint(self, is_best: bool = False, extra_info: dict = None):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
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
            print(f"  → Saved best model (val_loss: {self.best_val_loss:.4f})")
        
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
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint.get('history', self.history)
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int):
        """Full training loop."""
        print(f"\n{'='*60}")
        print("Starting v7 Training (Vector Geometric Edge Features)")
        print(f"{'='*60}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Edge feature dim (raw): {V7_RAW_EDGE_DIM}")
        print(f"  Early stopping patience: {self.config.early_stopping_patience}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_loss, emb_l2 = self.train_epoch()
            
            # Validate
            val_loss, mf_metrics, bp_metrics, cc_metrics = self.validate()
            
            # Scheduler step
            self.scheduler.step(val_loss)
            
            # Analyze embeddings periodically
            if (epoch + 1) % 5 == 0 or epoch == 0:
                emb_stats = analyze_learned_embeddings(self.model)
            else:
                emb_stats = {'avg_similarity': 0}
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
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
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Logging
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} {'(best)' if is_best else ''}")
            print(f"  Embedding L2: {emb_l2:.4f}")
            print(f"  MF - Fmax: {mf_metrics['fmax']:.4f}, AUPRC: {mf_metrics['micro_auprc']:.4f}")
            print(f"  BP - Fmax: {bp_metrics['fmax']:.4f}, AUPRC: {bp_metrics['micro_auprc']:.4f}")
            print(f"  CC - Fmax: {cc_metrics['fmax']:.4f}, AUPRC: {cc_metrics['micro_auprc']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Patience: {self.patience_counter}/{self.config.early_stopping_patience}")
            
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
        print(f"Best validation loss: {self.best_val_loss:.4f}")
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
            'model_version': 'v7',
            'edge_feature_dim': V7_RAW_EDGE_DIM
        }
        
        # Print results
        print(f"\n{'='*60}")
        print("TEST RESULTS (v7 - Vector Geometric Edge Features)")
        print(f"{'='*60}")
        print(f"MF - Fmax: {mf_metrics['fmax']:.4f}, AUPRC: {mf_metrics['micro_auprc']:.4f}")
        print(f"BP - Fmax: {bp_metrics['fmax']:.4f}, AUPRC: {bp_metrics['micro_auprc']:.4f}")
        print(f"CC - Fmax: {cc_metrics['fmax']:.4f}, AUPRC: {cc_metrics['micro_auprc']:.4f}")
        print(f"Combined - Fmax: {combined_metrics['fmax']:.4f}")
        print(f"\nEdge Features: {V7_RAW_EDGE_DIM}-dim (distance + direction + angles)")
        print(f"Embedding L2 Norm: {emb_stats['l2_norm']:.4f}")
        print(f"{'='*60}")
        
        return results


def compare_with_baselines(
    v7_results_path: str,
    v6_results_path: str = 'output_v6/checkpoints/test_results.json',
    v2_results_path: str = 'output/checkpoints/test_results.json'
):
    """
    Compare v7 results with v6 and v2 baselines.
    """
    print(f"\n{'='*60}")
    print("COMPARISON: v7 vs v6 vs v2")
    print(f"{'='*60}")
    
    # Load results
    with open(v7_results_path, 'r') as f:
        v7_results = json.load(f)
    
    v6_results = None
    v2_results = None
    
    if Path(v6_results_path).exists():
        with open(v6_results_path, 'r') as f:
            v6_results = json.load(f)
    
    if Path(v2_results_path).exists():
        with open(v2_results_path, 'r') as f:
            v2_results = json.load(f)
    
    # Build comparison table
    comparison = {
        'v7': {},
        'v6': {},
        'v2': {},
        'v7_vs_v6': {},
        'v7_vs_v2': {}
    }
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        v7_fmax = v7_results.get(ont, {}).get('fmax', 0)
        v6_fmax = v6_results.get(ont, {}).get('fmax', 0) if v6_results else 0
        v2_fmax = v2_results.get(ont, {}).get('fmax', 0) if v2_results else 0
        
        # Ensure values are numeric (handle string inputs from JSON)
        v7_fmax = float(v7_fmax) if v7_fmax else 0
        v6_fmax = float(v6_fmax) if v6_fmax else 0
        v2_fmax = float(v2_fmax) if v2_fmax else 0
        
        comparison['v7'][ont] = v7_fmax
        comparison['v6'][ont] = v6_fmax
        comparison['v2'][ont] = v2_fmax
        comparison['v7_vs_v6'][ont] = v7_fmax - v6_fmax if v6_results else None
        comparison['v7_vs_v2'][ont] = v7_fmax - v2_fmax if v2_results else None
    
    # Print comparison
    print("\n                 v2 (Baseline)   v6 (Learned)    v7 (Geometric)   Δ vs v6    Δ vs v2")
    print("-" * 90)
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        ont_name = ont.upper() if ont != 'combined' else 'Combined'
        v2_f = comparison['v2'].get(ont, 0)
        v6_f = comparison['v6'].get(ont, 0)
        v7_f = comparison['v7'].get(ont, 0)
        
        delta_v6 = comparison['v7_vs_v6'].get(ont)
        delta_v2 = comparison['v7_vs_v2'].get(ont)
        
        delta_v6_str = f"{delta_v6:+.4f}" if delta_v6 is not None else "N/A"
        delta_v2_str = f"{delta_v2:+.4f}" if delta_v2 is not None else "N/A"
        
        status_v6 = "✓" if delta_v6 and delta_v6 > 0 else "✗" if delta_v6 and delta_v6 < 0 else "="
        status_v2 = "✓" if delta_v2 and delta_v2 > 0 else "✗" if delta_v2 and delta_v2 < 0 else "="
        
        print(f"{ont_name:12} Fmax: {v2_f:.4f}         {v6_f:.4f}          {v7_f:.4f}        {delta_v6_str} {status_v6}  {delta_v2_str} {status_v2}")
    
    print("-" * 90)
    
    # Decision
    mf_improved_v6 = (comparison['v7_vs_v6'].get('mf') or 0) > 0.01
    combined_improved_v6 = (comparison['v7_vs_v6'].get('combined') or 0) > 0.005
    mf_improved_v2 = (comparison['v7_vs_v2'].get('mf') or 0) > 0.01
    combined_improved_v2 = (comparison['v7_vs_v2'].get('combined') or 0) > 0.005
    
    print("\nDecision Criteria (vs v6):")
    print(f"  MF Fmax improved by >1%: {mf_improved_v6}")
    print(f"  Combined Fmax improved by >0.5%: {combined_improved_v6}")
    
    if mf_improved_v6 and combined_improved_v6:
        recommendation = "ADOPT v7 - Geometric features provide improvement"
    elif mf_improved_v6 or combined_improved_v6:
        recommendation = "CONSIDER v7 - Partial improvement from geometric features"
    elif mf_improved_v2 or combined_improved_v2:
        recommendation = "RETAIN v7 over v2 - Better than baseline but not v6"
    else:
        recommendation = "RETAIN v6 - Geometric features did not improve performance"
    
    print(f"\n  → Recommendation: {recommendation}")
    print(f"{'='*60}")
    
    comparison['recommendation'] = recommendation
    
    return comparison


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train v7 model with vector geometric features')
    parser.add_argument('--graphs-dir', type=str, default='output_v7/graphs_v7',
                        help='Directory containing v7 graphs')
    parser.add_argument('--annotation-file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    parser.add_argument('--checkpoint-dir', type=str, default='output_v7/checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=100, help='Max epochs')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--embed-dim', type=int, default=64, 
                        help='Embedding dimension (from v6)')
    parser.add_argument('--embed-dropout', type=float, default=0.1,
                        help='Embedding dropout')
    parser.add_argument('--embed-l2', type=float, default=0.0,
                        help='Explicit embedding L2 regularization')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--compare', action='store_true',
                        help='Compare with v6/v2 results')
    parser.add_argument('--test-only', action='store_true',
                        help='Only run test evaluation')
    
    args = parser.parse_args()
    
    # Handle comparison mode
    if args.compare:
        v7_results_path = Path(args.checkpoint_dir) / 'test_results.json'
        if v7_results_path.exists():
            comparison = compare_with_baselines(str(v7_results_path))
            
            # Save comparison
            comparison_path = Path(args.checkpoint_dir).parent / 'v7_comparison_report.json'
            with open(comparison_path, 'w') as f:
                json.dump(comparison, f, indent=2)
            print(f"\nComparison saved to: {comparison_path}")
        else:
            print(f"Error: v7 test results not found at {v7_results_path}")
        return
    
    # Setup configs
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=0.001,
        weight_decay=0.01,
        epochs=args.epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=8
    )
    
    memory_config = MemoryConfig(
        max_batch_memory_mb=2000.0,
        clear_cache_every=50
    )
    
    # Create output directory
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logs_dir = checkpoint_dir.parent / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = logs_dir / f'train_v7_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
    
    print(f"\n{'='*60}")
    print("v7 Training Setup (Vector Geometric Edge Features)")
    print(f"{'='*60}")
    print(f"  Graphs directory: {args.graphs_dir}")
    print(f"  Annotations: {args.annotation_file}")
    print(f"  Checkpoint dir: {args.checkpoint_dir}")
    print(f"  Embedding dim: {args.embed_dim}")
    print(f"  Raw edge dim: {V7_RAW_EDGE_DIM}")
    print(f"  Log file: {log_file}")
    print(f"{'='*60}\n")
    
    # Get dataloaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        batch_size=training_config.batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )
    
    print(f"  Train: {len(train_loader.dataset)} graphs")
    print(f"  Val: {len(val_loader.dataset)} graphs")
    print(f"  Test: {len(test_loader.dataset)} graphs")
    
    # Get class counts
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    
    # Create v7 model
    print("\nCreating v7 model...")
    model = create_v7_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        embed_dim=args.embed_dim,
        hidden_channels=128,
        edge_dim=32,
        raw_edge_dim=V7_RAW_EDGE_DIM,
        num_layers=4,
        dropout=0.2,
        embedding_dropout=args.embed_dropout
    )
    
    # Create trainer
    trainer = TrainerV7(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=str(checkpoint_dir),
        use_edge_features=True,
        embedding_l2_lambda=args.embed_l2
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Test only mode
    if args.test_only:
        best_path = checkpoint_dir / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))
        
        test_results = trainer.test(test_loader)
        
        results_path = checkpoint_dir / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        print(f"\nTest results saved to: {results_path}")
        
        compare_with_baselines(str(results_path))
        return
    
    # Train
    history = trainer.train(num_epochs=training_config.epochs)
    
    # Test with best model
    print("\nLoading best model for testing...")
    best_path = checkpoint_dir / 'best.pt'
    if best_path.exists():
        trainer.load_checkpoint(str(best_path))
    
    test_results = trainer.test(test_loader)
    
    # Save test results
    results_path = checkpoint_dir / 'test_results.json'
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2, default=str)
    print(f"\nTest results saved to: {results_path}")
    
    # Save learned embeddings
    embeddings = model.get_learned_embeddings()
    embeddings_path = checkpoint_dir / 'learned_embeddings.pt'
    torch.save({
        'embeddings': embeddings,
        'amino_acids': AMINO_ACIDS,
        'analysis': test_results['embedding_analysis']
    }, embeddings_path)
    print(f"Learned embeddings saved to: {embeddings_path}")
    
    # Compare with baselines
    compare_with_baselines(str(results_path))
    
    print("\n✓ v7 training complete!")


if __name__ == '__main__':
    main()
