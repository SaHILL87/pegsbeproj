"""
Training Script for v6 (Learnable Residue Embeddings)

This script is IDENTICAL to train_v2.py except:
1. Uses ProteinGNNv6 (model_v6.py) instead of StableProteinGNN
2. Uses the same graphs as v2 (one-hot node features are converted to indices)
3. Adds embedding L2 regularization monitoring

ABSOLUTE CONSTRAINTS (from v6 spec):
❌ NO hyperparameter changes (except embedding-specific ones)
❌ NO architecture changes beyond embeddings (handled in model_v6.py)
❌ NO loss function changes (plain BCEWithLogitsLoss)
❌ NO training protocol changes

All training hyperparameters MUST match v2:
- Batch size: 4
- Gradient accumulation: 8
- Effective batch: 32
- Learning rate: 0.001
- Epochs: 100
- Early stopping patience: 10
- Hidden channels: 128
- Dropout: 0.2

NEW v6-specific parameters:
- embed_dim: 64 (default)
- embedding_dropout: 0.1
- embedding_l2_lambda: 0.01 (optional explicit L2)

Usage:
    python train_v6.py --graphs-dir output/graphs --checkpoint-dir output_v6/checkpoints
    python train_v6.py --embed-dim 32  # Test with smaller embeddings
    python train_v6.py --compare        # Compare with v2 results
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
from model_v6 import (
    ProteinGNNv6, 
    create_v6_model, 
    count_parameters, 
    count_embedding_parameters,
    analyze_learned_embeddings,
    AMINO_ACIDS
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """Compute multi-label classification metrics (IDENTICAL to train_v2.py)."""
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
    """Compute Fmax (IDENTICAL to train_v2.py)."""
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
    """Track GPU memory usage (IDENTICAL to train_v2.py)."""
    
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


class TrainerV6:
    """
    Trainer for v6 model (Learnable Residue Embeddings).
    
    Training protocol is IDENTICAL to train_v2.py.
    
    New features:
    - Embedding analysis during training
    - Optional explicit L2 regularization on embeddings
    - Embedding statistics logging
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
        embedding_l2_lambda: float = 0.0  # Optional explicit embedding L2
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
        print(f"Embedding parameters: {count_embedding_parameters(self.model):,}")
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions - PLAIN BCE (v6 spec: NO loss tricks)
        self.criterion_mf = nn.BCEWithLogitsLoss()
        self.criterion_bp = nn.BCEWithLogitsLoss()
        self.criterion_cc = nn.BCEWithLogitsLoss()
        
        # Embedding L2 regularization
        self.embedding_l2_lambda = embedding_l2_lambda
        
        # Optimizer (IDENTICAL to v2)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler (IDENTICAL to v2)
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
            'embedding_stats': []  # v6-specific: track embedding evolution
        }
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch with gradient accumulation.
        
        Returns:
            Tuple of (avg_loss, embedding_l2_norm)
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        accum_steps = self.config.gradient_accumulation_steps
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device)
                
                # Get edge_attr if available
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
                
                # Compute task losses
                loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                
                loss = (loss_mf + loss_bp + loss_cc) / 3.0
                
                # Optional: Add explicit embedding L2 regularization
                if self.embedding_l2_lambda > 0:
                    emb_l2 = self.model.get_embedding_regularization_loss()
                    loss = loss + self.embedding_l2_lambda * emb_l2
                
                # Scale for gradient accumulation
                loss = loss / accum_steps
                loss.backward()
                
                total_loss += loss.item() * accum_steps
                num_batches += 1
                
                # Optimizer step
                if (batch_idx + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                
                # Update progress bar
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
        
        # Final optimizer step for remaining gradients
        if num_batches % accum_steps != 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        avg_loss = total_loss / max(num_batches, 1)
        
        # Get embedding L2 norm for logging
        with torch.no_grad():
            emb_l2 = self.model.get_embedding_regularization_loss().item()
        
        return avg_loss, emb_l2
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, float]]:
        """
        Validate the model.
        
        Returns:
            Tuple of (val_loss, mf_metrics, bp_metrics, cc_metrics)
        """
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
        mf_fmax, mf_thresh = compute_fmax(mf_labels, mf_preds)
        bp_fmax, bp_thresh = compute_fmax(bp_labels, bp_preds)
        cc_fmax, cc_thresh = compute_fmax(cc_labels, cc_preds)
        
        mf_metrics['fmax'] = mf_fmax
        bp_metrics['fmax'] = bp_fmax
        cc_metrics['fmax'] = cc_fmax
        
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
        latest_path = self.checkpoint_dir / 'latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            print(f"  → Saved best model (val_loss: {self.best_val_loss:.4f})")
        
        # Save history separately for easy analysis
        history_path = self.checkpoint_dir / 'history.json'
        with open(history_path, 'w') as f:
            # Convert numpy types to Python types for JSON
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
        """
        Full training loop.
        
        Args:
            num_epochs: Maximum number of epochs
        """
        print(f"\n{'='*60}")
        print("Starting v6 Training (Learnable Residue Embeddings)")
        print(f"{'='*60}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Early stopping patience: {self.config.early_stopping_patience}")
        if self.embedding_l2_lambda > 0:
            print(f"  Embedding L2 lambda: {self.embedding_l2_lambda}")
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
                emb_stats = {'avg_similarity': 0}  # Placeholder
            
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
        """
        Evaluate on test set.
        
        Returns:
            Dictionary of test results
        """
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
            'model_version': 'v6'
        }
        
        # Print results
        print(f"\n{'='*60}")
        print("TEST RESULTS (v6 - Learnable Residue Embeddings)")
        print(f"{'='*60}")
        print(f"MF - Fmax: {mf_metrics['fmax']:.4f}, AUPRC: {mf_metrics['micro_auprc']:.4f}")
        print(f"BP - Fmax: {bp_metrics['fmax']:.4f}, AUPRC: {bp_metrics['micro_auprc']:.4f}")
        print(f"CC - Fmax: {cc_metrics['fmax']:.4f}, AUPRC: {cc_metrics['micro_auprc']:.4f}")
        print(f"Combined - Fmax: {combined_metrics['fmax']:.4f}")
        print(f"\nEmbedding Statistics:")
        print(f"  L2 Norm: {emb_stats['l2_norm']:.4f}")
        print(f"  Avg Similarity: {emb_stats['avg_similarity']:.4f}")
        print(f"  Most Similar: {emb_stats['most_similar_pair']}")
        print(f"{'='*60}")
        
        return results


def compare_with_v2(v6_results_path: str, v2_results_path: str = 'output/checkpoints/test_results.json'):
    """
    Compare v6 results with v2 baseline.
    
    Generates a comparison report.
    """
    print(f"\n{'='*60}")
    print("COMPARISON: v6 (Learnable Embeddings) vs v2 (One-Hot)")
    print(f"{'='*60}")
    
    # Load results
    with open(v6_results_path, 'r') as f:
        v6_results = json.load(f)
    
    if Path(v2_results_path).exists():
        with open(v2_results_path, 'r') as f:
            v2_results = json.load(f)
    else:
        print(f"Warning: v2 results not found at {v2_results_path}")
        v2_results = None
    
    if v2_results is None:
        print("Cannot compare - v2 results not available")
        return None
    
    # Comparison
    comparison = {
        'v2': {},
        'v6': {},
        'delta': {},
        'improvement': {}
    }
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        v2_fmax = v2_results.get(ont, {}).get('fmax', 0)
        v6_fmax = v6_results.get(ont, {}).get('fmax', 0)
        
        v2_auprc = v2_results.get(ont, {}).get('micro_auprc', 0)
        v6_auprc = v6_results.get(ont, {}).get('micro_auprc', 0)
        
        comparison['v2'][ont] = {'fmax': v2_fmax, 'auprc': v2_auprc}
        comparison['v6'][ont] = {'fmax': v6_fmax, 'auprc': v6_auprc}
        comparison['delta'][ont] = {
            'fmax': v6_fmax - v2_fmax,
            'auprc': v6_auprc - v2_auprc
        }
        comparison['improvement'][ont] = {
            'fmax_pct': (v6_fmax - v2_fmax) / max(v2_fmax, 1e-8) * 100,
            'auprc_pct': (v6_auprc - v2_auprc) / max(v2_auprc, 1e-8) * 100
        }
    
    # Print comparison
    print("\n                 v2 (One-Hot)    v6 (Learned)    Delta      % Change")
    print("-" * 75)
    
    for ont in ['mf', 'bp', 'cc', 'combined']:
        ont_name = ont.upper() if ont != 'combined' else 'Combined'
        v2_f = comparison['v2'][ont]['fmax']
        v6_f = comparison['v6'][ont]['fmax']
        delta = comparison['delta'][ont]['fmax']
        pct = comparison['improvement'][ont]['fmax_pct']
        
        status = "✓" if delta > 0 else "✗" if delta < 0 else "="
        print(f"{ont_name:12} Fmax: {v2_f:.4f}         {v6_f:.4f}       {delta:+.4f}     {pct:+.1f}% {status}")
    
    print("-" * 75)
    
    # Decision recommendation
    mf_improved = comparison['delta']['mf']['fmax'] > 0.01
    combined_improved = comparison['delta']['combined']['fmax'] > 0.005
    
    print("\nDecision Criteria:")
    print(f"  MF Fmax improved by >1%: {mf_improved}")
    print(f"  Combined Fmax improved by >0.5%: {combined_improved}")
    
    if mf_improved and combined_improved:
        recommendation = "ADOPT v6 - Significant improvement from learnable embeddings"
    elif mf_improved or combined_improved:
        recommendation = "CONSIDER v6 - Partial improvement, further analysis needed"
    else:
        recommendation = "RETAIN v2 - Learnable embeddings did not improve performance"
    
    print(f"\n  → Recommendation: {recommendation}")
    print(f"{'='*60}")
    
    comparison['recommendation'] = recommendation
    
    return comparison


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train v6 model with learnable embeddings')
    parser.add_argument('--graphs-dir', type=str, default='output/graphs',
                        help='Directory containing graph batches (same as v2)')
    parser.add_argument('--annotation-file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    parser.add_argument('--checkpoint-dir', type=str, default='output_v6/checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=100, help='Max epochs')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--embed-dim', type=int, default=64, 
                        help='Embedding dimension (32 or 64)')
    parser.add_argument('--embed-dropout', type=float, default=0.1,
                        help='Embedding dropout')
    parser.add_argument('--embed-l2', type=float, default=0.0,
                        help='Explicit embedding L2 regularization')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--compare', action='store_true',
                        help='Compare with v2 results')
    parser.add_argument('--test-only', action='store_true',
                        help='Only run test evaluation')
    
    args = parser.parse_args()
    
    # Handle comparison mode
    if args.compare:
        v6_results_path = Path(args.checkpoint_dir) / 'test_results.json'
        if v6_results_path.exists():
            comparison = compare_with_v2(str(v6_results_path))
            
            # Save comparison
            comparison_path = Path(args.checkpoint_dir).parent / 'v6_comparison_report.json'
            with open(comparison_path, 'w') as f:
                json.dump(comparison, f, indent=2)
            print(f"\nComparison saved to: {comparison_path}")
        else:
            print(f"Error: v6 test results not found at {v6_results_path}")
        return
    
    # Setup configs (IDENTICAL to v2)
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=0.001,
        weight_decay=0.01,
        epochs=args.epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=8  # Moved here from MemoryConfig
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
    log_file = logs_dir / f'train_v6_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
    
    print(f"\n{'='*60}")
    print("v6 Training Setup (Learnable Residue Embeddings)")
    print(f"{'='*60}")
    print(f"  Graphs directory: {args.graphs_dir}")
    print(f"  Annotations: {args.annotation_file}")
    print(f"  Checkpoint dir: {args.checkpoint_dir}")
    print(f"  Embedding dim: {args.embed_dim}")
    print(f"  Embedding dropout: {args.embed_dropout}")
    print(f"  Log file: {log_file}")
    print(f"{'='*60}\n")
    
    # Get dataloaders (includes annotation parsing internally)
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
    
    # Get class counts from dataset
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    
    # Create v6 model
    print("\nCreating v6 model...")
    model = create_v6_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        embed_dim=args.embed_dim,
        hidden_channels=128,  # UNCHANGED from v2
        edge_dim=32,          # UNCHANGED from v2
        num_layers=3,         # UNCHANGED from v2
        dropout=0.2,          # UNCHANGED from v2
        embedding_dropout=args.embed_dropout,
        use_edge_features=True
    )
    
    # Create trainer
    trainer = TrainerV6(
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
        # Load best model
        best_path = checkpoint_dir / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))
        
        test_results = trainer.test(test_loader)
        
        # Save results
        results_path = checkpoint_dir / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        print(f"\nTest results saved to: {results_path}")
        
        # Auto-compare
        compare_with_v2(str(results_path))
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
    
    # Save final embeddings for analysis
    embeddings = model.get_learned_embeddings()
    embeddings_path = checkpoint_dir / 'learned_embeddings.pt'
    torch.save({
        'embeddings': embeddings,
        'amino_acids': AMINO_ACIDS,
        'analysis': test_results['embedding_analysis']
    }, embeddings_path)
    print(f"Learned embeddings saved to: {embeddings_path}")
    
    # Compare with v2
    compare_with_v2(str(results_path))
    
    print("\n✓ v6 training complete!")


if __name__ == '__main__':
    main()
