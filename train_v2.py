"""
Memory-Efficient Training Script for Protein Function Prediction

Features:
1. Gradient accumulation for effective larger batch sizes
2. Memory monitoring and automatic cache clearing
3. Early stopping with patience
4. Mixed precision training (optional)
5. Proper checkpointing
6. Robust error handling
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
from model_v2 import ProteinGNNv2, ProteinGNNLite, create_model, count_parameters

# Import stable model (edge-aware GINEConv)
try:
    from model_stable import StableProteinGNN, create_stable_model, count_parameters as count_params_stable
    HAS_STABLE_MODEL = True
except ImportError:
    HAS_STABLE_MODEL = False
    print("Warning: model_stable.py not found, falling back to v2 model")

# Import improved model and loss (optional)
try:
    from model_improved import ImprovedProteinGNN, AsymmetricLoss, create_improved_model
    HAS_IMPROVED_MODEL = True
except ImportError:
    HAS_IMPROVED_MODEL = False


def compute_metrics(
    y_true: np.ndarray, 
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute multi-label classification metrics.
    
    Args:
        y_true: Ground truth labels [N, C]
        y_pred: Predicted probabilities [N, C]
        threshold: Threshold for binary predictions
        
    Returns:
        Dictionary of metrics
    """
    # Apply threshold for binary predictions
    y_binary = (y_pred >= threshold).astype(np.float32)
    
    # Micro metrics
    tp = np.sum(y_true * y_binary)
    fp = np.sum((1 - y_true) * y_binary)
    fn = np.sum(y_true * (1 - y_binary))
    
    micro_precision = tp / (tp + fp + 1e-8)
    micro_recall = tp / (tp + fn + 1e-8)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8)
    
    # Compute AUPRC (simplified, per-class average)
    from sklearn.metrics import average_precision_score
    
    try:
        # Filter out classes with no positive samples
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
    """
    Compute Fmax (maximum F1 over all thresholds).
    
    This is a key metric for protein function prediction.
    
    Returns:
        Tuple of (best_f1, best_threshold)
    """
    best_f1 = 0.0
    best_threshold = 0.5
    
    # Search wider range of thresholds, including very low ones
    # (important when model outputs low probabilities)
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


class Trainer:
    """
    Memory-efficient trainer for protein function prediction.
    
    VALIDATION PHASE SETTINGS:
    - AMP disabled by default (more stable)
    - BCE loss (not ASL) for baseline
    - Explicit batch logging
    - Edge features passed to model
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        class_weights: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        checkpoint_dir: str = 'checkpoints',
        use_amp: bool = False,  # DISABLED for validation phase (stability)
        use_asl: bool = False,  # DISABLED for validation phase (use plain BCE)
        use_edge_features: bool = True  # Pass edge_attr to model
    ):
        self.config = config
        self.memory_config = memory_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        
        # Model
        self.model = model.to(self.device)
        print(f"Model parameters: {count_parameters(self.model):,}")
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions - use Asymmetric Loss if available, otherwise BCE
        self.use_asl = use_asl
        if use_asl and HAS_IMPROVED_MODEL:
            print("Using Asymmetric Loss (better for class imbalance)")
            self.criterion_mf = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)
            self.criterion_bp = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)
            self.criterion_cc = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)
        elif class_weights is not None:
            mf_weights, bp_weights, cc_weights = class_weights
            self.criterion_mf = nn.BCEWithLogitsLoss(pos_weight=mf_weights.to(self.device))
            self.criterion_bp = nn.BCEWithLogitsLoss(pos_weight=bp_weights.to(self.device))
            self.criterion_cc = nn.BCEWithLogitsLoss(pos_weight=cc_weights.to(self.device))
        else:
            self.criterion_mf = nn.BCEWithLogitsLoss()
            self.criterion_bp = nn.BCEWithLogitsLoss()
            self.criterion_cc = nn.BCEWithLogitsLoss()
        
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
        
        # Mixed precision
        self.use_amp = use_amp and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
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
            'learning_rate': []
        }
        
        # Logging counters for validation phase
        self.total_graphs_seen = 0
        self.total_batches_processed = 0
        self.oom_count = 0
        self.skipped_batches = 0
    
    def train_epoch(self) -> float:
        """Train for one epoch with gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        graphs_this_epoch = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device)
                batch_graphs = batch.num_graphs if hasattr(batch, 'num_graphs') else batch.y_mf.shape[0]
                graphs_this_epoch += batch_graphs
                
                # Get edge_attr if available and model supports it
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                # Forward pass with optional mixed precision
                if self.use_amp:
                    with autocast():
                        # Pass edge_attr if model accepts it
                        if self.use_edge_features and edge_attr is not None:
                            mf_logits, bp_logits, cc_logits = self.model(
                                batch.x, batch.edge_index, batch.batch, edge_attr
                            )
                        else:
                            mf_logits, bp_logits, cc_logits = self.model(
                                batch.x, batch.edge_index, batch.batch
                            )
                        
                        loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                        loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                        loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                        
                        loss = (loss_mf + loss_bp + loss_cc) / 3
                        loss = loss / self.config.gradient_accumulation_steps
                    
                    # Backward with scaling
                    self.scaler.scale(loss).backward()
                else:
                    # Pass edge_attr if model accepts it
                    if self.use_edge_features and edge_attr is not None:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch, edge_attr
                        )
                    else:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch
                        )
                    
                    loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                    loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                    loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                    
                    loss = (loss_mf + loss_bp + loss_cc) / 3
                    loss = loss / self.config.gradient_accumulation_steps
                    
                    loss.backward()
                
                # Gradient accumulation step
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                        self.optimizer.step()
                    
                    self.optimizer.zero_grad()
                
                total_loss += loss.item() * self.config.gradient_accumulation_steps
                num_batches += 1
                
                # Update progress bar
                current_mem = self.memory_tracker.update()
                pbar.set_postfix({
                    'loss': f'{loss.item() * self.config.gradient_accumulation_steps:.4f}',
                    'mem': f'{current_mem:.2f}GB'
                })
                
                # Periodic cache clearing
                if self.memory_config.clear_cache_every > 0 and batch_idx % self.memory_config.clear_cache_every == 0:
                    self.memory_tracker.clear_cache()
                    
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    self.oom_count += 1
                    self.skipped_batches += 1
                    print(f"\n[OOM #{self.oom_count}] Batch {batch_idx} skipped (graphs: {batch_graphs}), clearing cache...")
                    self.memory_tracker.clear_cache()
                    self.optimizer.zero_grad()
                    continue
                else:
                    raise e
        
        # Update total counters
        self.total_graphs_seen += graphs_this_epoch
        self.total_batches_processed += num_batches
        
        return total_loss / max(num_batches, 1)
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        val_graphs = 0
        
        all_preds_mf, all_preds_bp, all_preds_cc = [], [], []
        all_labels_mf, all_labels_bp, all_labels_cc = [], [], []
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.epoch + 1} [Val]")
        
        for batch in pbar:
            try:
                batch = batch.to(self.device)
                val_graphs += batch.y_mf.shape[0]
                
                # Get edge_attr if available
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                if self.use_amp:
                    with autocast():
                        if self.use_edge_features and edge_attr is not None:
                            mf_logits, bp_logits, cc_logits = self.model(
                                batch.x, batch.edge_index, batch.batch, edge_attr
                            )
                        else:
                            mf_logits, bp_logits, cc_logits = self.model(
                                batch.x, batch.edge_index, batch.batch
                            )
                else:
                    if self.use_edge_features and edge_attr is not None:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch, edge_attr
                        )
                    else:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch
                        )
                
                loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                loss = (loss_mf + loss_bp + loss_cc) / 3
                
                total_loss += loss.item()
                num_batches += 1
                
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
                    self.memory_tracker.clear_cache()
                    continue
                raise e
        
        avg_loss = total_loss / max(num_batches, 1)
        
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
            # Add prediction statistics for debugging
            metrics[f'{name}_pred_mean'] = float(np.mean(pred))
            metrics[f'{name}_pred_max'] = float(np.max(pred))
        
        # Combined metrics
        all_preds = np.concatenate([preds_mf, preds_bp, preds_cc], axis=1)
        all_labels = np.concatenate([labels_mf, labels_bp, labels_cc], axis=1)
        combined = compute_metrics(all_labels, all_preds)
        metrics['combined_micro_f1'] = combined['micro_f1']
        metrics['combined_auprc'] = combined['micro_auprc']
        combined_fmax, combined_thresh = compute_fmax(all_labels, all_preds)
        metrics['combined_fmax'] = combined_fmax
        metrics['combined_best_thresh'] = combined_thresh
        
        return avg_loss, metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'config': {
                'learning_rate': self.config.learning_rate,
                'batch_size': self.config.batch_size,
                'weight_decay': self.config.weight_decay
            }
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')
        
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / 'best.pt')
            print(f"  Saved best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int, resume_from: Optional[str] = None):
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            resume_from: Path to checkpoint to resume from
        """
        if resume_from and Path(resume_from).exists():
            self.load_checkpoint(resume_from)
        
        start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"Starting training for {num_epochs} epochs")
        print(f"{'='*60}\n")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Log
            epoch_time = time.time() - epoch_start
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_metrics'].append(val_metrics)
            self.history['learning_rate'].append(current_lr)
            
            # Print nicely formatted tabulated output
            print(f"\n{'='*70}")
            print(f"Epoch {epoch + 1}/{num_epochs} | Time: {epoch_time:.1f}s | LR: {current_lr:.2e}")
            print(f"{'='*70}")
            print(f"  {'Metric':<12} {'Train':<10} {'Val':<10}")
            print(f"  {'-'*32}")
            print(f"  {'Loss':<12} {train_loss:<10.4f} {val_loss:<10.4f}")
            print()
            
            # Per-ontology metrics table
            print(f"  {'Ontology':<8} {'Fmax':<8} {'F1@0.5':<8} {'Thresh':<8} {'PredMean':<10} {'PredMax':<8}")
            print(f"  {'-'*58}")
            for ont in ['mf', 'bp', 'cc']:
                fmax = val_metrics.get(f'{ont}_fmax', 0)
                f1 = val_metrics.get(f'{ont}_micro_f1', 0)
                thresh = val_metrics.get(f'{ont}_best_thresh', 0.5)
                pred_mean = val_metrics.get(f'{ont}_pred_mean', 0)
                pred_max = val_metrics.get(f'{ont}_pred_max', 0)
                print(f"  {ont.upper():<8} {fmax:<8.4f} {f1:<8.4f} {thresh:<8.2f} {pred_mean:<10.4f} {pred_max:<8.4f}")
            print(f"  {'-'*58}")
            print(f"  {'Combined':<8} {val_metrics['combined_fmax']:<8.4f} {val_metrics['combined_micro_f1']:<8.4f} {val_metrics.get('combined_best_thresh', 0.5):<8.2f}")
            
            # Memory info
            mem_stats = self.memory_tracker.get_stats()
            print(f"\n  GPU Memory: {mem_stats['allocated_gb']:.2f}GB allocated, {mem_stats['peak_gb']:.2f}GB peak")
            
            # Validation phase logging
            print(f"  Total graphs seen: {self.total_graphs_seen} | OOM events: {self.oom_count} | Skipped batches: {self.skipped_batches}")
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping after {epoch + 1} epochs")
                break
            
            # Clear cache between epochs
            self.memory_tracker.clear_cache()
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 60:.1f} minutes")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
        # Save final history (convert numpy types to python types for JSON)
        def convert_to_serializable(obj):
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            return obj
        
        with open(self.checkpoint_dir / 'history.json', 'w') as f:
            json.dump(convert_to_serializable(self.history), f, indent=2)
        
        return self.history


def train_model(
    graphs_dir: str,
    annotation_file: str,
    checkpoint_dir: str = 'checkpoints',
    batch_size: int = 4,  # Conservative for validation phase
    hidden_channels: int = 128,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    use_lite_model: bool = False,
    gradient_accumulation: int = 8,  # Effective batch = 32
    use_class_weights: bool = False,  # Disabled for validation phase
    resume_from: Optional[str] = None,
    max_nodes: int = 1000,
    max_edges: int = 20000,
    use_stable_model: bool = True,  # Use stable GINE architecture (recommended)
    use_improved_model: bool = False,  # Use improved architecture (disabled for validation)
    use_asl: bool = False,  # Disabled for validation phase (use plain BCE)
    use_amp: bool = False,  # Disabled for validation phase (stability)
    use_edge_features: bool = True  # Use edge distances
):
    """
    Main training function - VALIDATION PHASE SETTINGS.
    
    Default settings are conservative for systems validation:
    - Small batch size (4) with gradient accumulation (8) = effective 32
    - Plain BCE loss (no ASL)
    - No AMP (more stable gradients)
    - No class weights initially
    - Stable GINE model with edge features
    
    Args:
        graphs_dir: Directory with preprocessed graphs
        annotation_file: Path to GO annotation file
        checkpoint_dir: Directory for checkpoints
        batch_size: Batch size (default: 4 for memory safety)
        hidden_channels: Hidden layer dimension
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        use_lite_model: Use lightweight model (deprecated, use stable_model)
        gradient_accumulation: Gradient accumulation steps
        use_class_weights: Use class weights for imbalanced labels
        resume_from: Checkpoint path to resume from
        max_nodes: Maximum nodes per graph
        max_edges: Maximum edges per graph
        use_stable_model: Use stable GINE architecture (recommended)
        use_improved_model: Use improved architecture
        use_asl: Use Asymmetric Loss
        use_amp: Use automatic mixed precision
        use_edge_features: Pass edge distances to model
    """
    print(f"\n{'='*60}")
    print("Protein Function Prediction - Training")
    print(f"{'='*60}")
    
    # Log validation phase settings
    print("\n[VALIDATION PHASE SETTINGS]")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation}")
    print(f"  Effective batch: {batch_size * gradient_accumulation}")
    print(f"  Use stable model (GINE): {use_stable_model}")
    print(f"  Use edge features: {use_edge_features}")
    print(f"  Use AMP: {use_amp}")
    print(f"  Use ASL: {use_asl}")
    print(f"  Use class weights: {use_class_weights}")
    
    # Create configs
    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation,
        epochs=num_epochs
    )
    
    memory_config = MemoryConfig()
    
    # Create dataloaders
    print("\nLoading data...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        batch_size=batch_size,
        num_workers=0,  # Safer for memory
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
    
    # Create model
    print("\nCreating model...")
    
    # Priority: stable_model > improved_model > standard model
    if use_stable_model and HAS_STABLE_MODEL:
        print("Using STABLE model architecture (GINEConv with edge features)")
        model = create_stable_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            hidden_channels=hidden_channels,
            edge_dim=32,
            num_layers=3,  # Depth-limited
            dropout=0.2,
            use_edge_features=use_edge_features
        )
    elif use_improved_model and HAS_IMPROVED_MODEL:
        print("Using IMPROVED model architecture (GIN+GAT, bigger heads)")
        model = create_improved_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            hidden_channels=hidden_channels,
            num_layers=4,
            dropout=0.3
        )
    else:
        print("Using standard model architecture")
        model = create_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            hidden_channels=hidden_channels,
            lite=use_lite_model
        )
    
    # Get class weights
    class_weights = None
    if use_class_weights:
        print("Computing class weights...")
        class_weights = train_dataset.compute_class_weights()
    
    # Create trainer with validation phase settings
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        class_weights=class_weights,
        checkpoint_dir=checkpoint_dir,
        use_amp=use_amp,  # Disabled by default for validation phase
        use_asl=use_asl and HAS_IMPROVED_MODEL,  # Disabled by default
        use_edge_features=use_edge_features  # Pass edge_attr to model
    )
    
    # Print dataset statistics before training
    print(f"\n[DATASET STATISTICS]")
    print(f"  Total training graphs: {len(train_loader.dataset)}")
    print(f"  Total validation graphs: {len(val_loader.dataset)}")
    print(f"  Total test graphs: {len(test_loader.dataset)}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Graphs per effective batch: {batch_size * gradient_accumulation}")
    
    # Train
    history = trainer.train(num_epochs=num_epochs, resume_from=resume_from)
    
    # Final evaluation on test set
    print("\nFinal evaluation on test set...")
    trainer.val_loader = test_loader
    test_loss, test_metrics = trainer.validate()
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Combined F1: {test_metrics['combined_micro_f1']:.4f}")
    print(f"  Combined Fmax: {test_metrics['combined_fmax']:.4f}")
    print(f"  MF Fmax: {test_metrics['mf_fmax']:.4f}")
    print(f"  BP Fmax: {test_metrics['bp_fmax']:.4f}")
    print(f"  CC Fmax: {test_metrics['cc_fmax']:.4f}")
    
    # Save test results (convert numpy types for JSON)
    def to_python(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        return obj
    
    with open(Path(checkpoint_dir) / 'test_results.json', 'w') as f:
        json.dump({
            'test_loss': to_python(test_loss),
            **{k: to_python(v) for k, v in test_metrics.items()}
        }, f, indent=2)
    
    return history, test_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train protein function prediction model')
    parser.add_argument('--graphs-dir', type=str, default='output/graphs_10gb',
                        help='Directory with preprocessed graphs')
    parser.add_argument('--annotation-file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation file')
    parser.add_argument('--checkpoint-dir', type=str, default='output/checkpoints_10gb',
                        help='Directory for checkpoints')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size (default: 4 for validation phase)')
    parser.add_argument('--hidden-channels', type=int, default=128,
                        help='Hidden layer dimension')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--lite', action='store_true',
                        help='Use lightweight model (deprecated)')
    parser.add_argument('--grad-accum', type=int, default=8,
                        help='Gradient accumulation steps (default: 8)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--max-nodes', type=int, default=1000,
                        help='Maximum nodes per graph')
    parser.add_argument('--max-edges', type=int, default=20000,
                        help='Maximum edges per graph')
    # Validation phase flags
    parser.add_argument('--no-stable-model', action='store_true',
                        help='Disable stable GINE model (use v2 instead)')
    parser.add_argument('--use-improved', action='store_true',
                        help='Use improved model (GIN+GAT)')
    parser.add_argument('--use-asl', action='store_true',
                        help='Use Asymmetric Loss (disabled by default)')
    parser.add_argument('--use-amp', action='store_true',
                        help='Use AMP (disabled by default)')
    parser.add_argument('--use-class-weights', action='store_true',
                        help='Use class weights (disabled by default)')
    parser.add_argument('--no-edge-features', action='store_true',
                        help='Disable edge features')
    
    args = parser.parse_args()
    
    train_model(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        use_lite_model=args.lite,
        gradient_accumulation=args.grad_accum,
        resume_from=args.resume,
        max_nodes=args.max_nodes,
        max_edges=args.max_edges,
        use_stable_model=not args.no_stable_model,
        use_improved_model=args.use_improved,
        use_asl=args.use_asl,
        use_amp=args.use_amp,
        use_class_weights=args.use_class_weights,
        use_edge_features=not args.no_edge_features
    )
