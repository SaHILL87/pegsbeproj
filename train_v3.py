"""
Enhanced Training Script for Protein Function Prediction (v3)

Improvements over train_v2.py:
1. Ontology-Aware Loss Weighting (MF=1.0, CC=0.7, BP=0.5)
2. Asymmetric Loss (ASL) with conservative settings
3. Class-Prior Bias Initialization
4. All outputs stored in separate directories (output_v3/)

Settings:
- ASL: gamma_pos=0, gamma_neg=2, clip=0.05
- Loss weights: MF=1.0, CC=0.7, BP=0.5
- Bias init: log(p / (1-p)) where p = class frequency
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


# =============================================================================
# Asymmetric Loss (Conservative Settings)
# =============================================================================

class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Multi-Label Classification.
    
    Paper: "Asymmetric Loss For Multi-Label Classification" (ICCV 2021)
    
    Conservative settings for protein function prediction:
    - gamma_pos=0: No extra focus on hard positives
    - gamma_neg=2: Moderate down-weighting of easy negatives
    - clip=0.05: Small probability margin for stability
    """
    
    def __init__(
        self, 
        gamma_neg: float = 2.0,     # Down-weight easy negatives
        gamma_pos: float = 0.0,     # No focal on positives (conservative)
        clip: float = 0.05,         # Probability clipping margin
        reduction: str = 'mean'
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [batch_size, num_classes] - raw logits (before sigmoid)
            targets: [batch_size, num_classes] - binary labels (0 or 1)
        
        Returns:
            Scalar loss value
        """
        # Convert logits to probabilities
        probs = torch.sigmoid(logits)
        
        # Asymmetric clipping for negatives (prevents easy negatives from dominating)
        probs_pos = probs
        probs_neg = (probs - self.clip).clamp(min=0)  # Shift negatives down
        
        # Basic cross-entropy terms
        loss_pos = targets * torch.log(probs_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log((1 - probs_neg).clamp(min=1e-8))
        
        # Asymmetric focusing factors
        # For positives: (1 - p)^gamma_pos (soft focus on hard positives)
        # For negatives: p^gamma_neg (strong focus on hard negatives)
        pt_pos = probs_pos
        pt_neg = probs_neg
        
        # Compute focusing weights
        focal_weight_pos = (1 - pt_pos) ** self.gamma_pos if self.gamma_pos > 0 else 1.0
        focal_weight_neg = pt_neg ** self.gamma_neg if self.gamma_neg > 0 else 1.0
        
        # Combine loss terms
        loss = -focal_weight_pos * loss_pos - focal_weight_neg * loss_neg
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


# =============================================================================
# Class-Prior Bias Initialization
# =============================================================================

def compute_class_frequencies(
    dataloader: DataLoader,
    num_mf: int,
    num_bp: int,
    num_cc: int,
    device: torch.device = torch.device('cpu')
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute class frequencies from training data.
    
    Args:
        dataloader: Training dataloader
        num_mf, num_bp, num_cc: Number of classes per ontology
        device: Device to use
        
    Returns:
        Tuple of (mf_freq, bp_freq, cc_freq) tensors
    """
    mf_counts = torch.zeros(num_mf, device=device)
    bp_counts = torch.zeros(num_bp, device=device)
    cc_counts = torch.zeros(num_cc, device=device)
    total_samples = 0
    
    print("Computing class frequencies for bias initialization...")
    for batch in tqdm(dataloader, desc="Computing class frequencies"):
        batch_size = batch.y_mf.shape[0]
        total_samples += batch_size
        
        mf_counts += batch.y_mf.sum(dim=0).to(device)
        bp_counts += batch.y_bp.sum(dim=0).to(device)
        cc_counts += batch.y_cc.sum(dim=0).to(device)
    
    # Convert to frequencies
    mf_freq = mf_counts / total_samples
    bp_freq = bp_counts / total_samples
    cc_freq = cc_counts / total_samples
    
    # Clamp to avoid log(0) or log(inf)
    eps = 1e-5
    mf_freq = mf_freq.clamp(eps, 1 - eps)
    bp_freq = bp_freq.clamp(eps, 1 - eps)
    cc_freq = cc_freq.clamp(eps, 1 - eps)
    
    print(f"  MF: mean_freq={mf_freq.mean():.4f}, min={mf_freq.min():.4f}, max={mf_freq.max():.4f}")
    print(f"  BP: mean_freq={bp_freq.mean():.4f}, min={bp_freq.min():.4f}, max={bp_freq.max():.4f}")
    print(f"  CC: mean_freq={cc_freq.mean():.4f}, min={cc_freq.min():.4f}, max={cc_freq.max():.4f}")
    
    return mf_freq, bp_freq, cc_freq


def initialize_bias_from_frequencies(
    model: nn.Module,
    mf_freq: torch.Tensor,
    bp_freq: torch.Tensor,
    cc_freq: torch.Tensor
):
    """
    Initialize output layer biases using class frequencies.
    
    bias = log(p / (1 - p))
    
    This helps the model start with calibrated predictions based on
    prior class probabilities, improving early training and Fmax.
    """
    # Compute log-odds (logit of frequency)
    mf_bias = torch.log(mf_freq / (1 - mf_freq))
    bp_bias = torch.log(bp_freq / (1 - bp_freq))
    cc_bias = torch.log(cc_freq / (1 - cc_freq))
    
    # Find and initialize the prediction heads
    # For StableProteinGNN, the heads are: head_mf, head_bp, head_cc
    # Each head has a Sequential with final layer being Linear
    
    def init_head_bias(head, bias_values):
        """Initialize the final linear layer's bias in a prediction head."""
        # Find the last Linear layer in the head
        for module in reversed(list(head.modules())):
            if isinstance(module, nn.Linear):
                if module.bias is not None and module.bias.shape[0] == len(bias_values):
                    with torch.no_grad():
                        module.bias.copy_(bias_values)
                    return True
        return False
    
    # Try to initialize heads
    if hasattr(model, 'head_mf'):
        if init_head_bias(model.head_mf, mf_bias):
            print("  Initialized MF head bias from class frequencies")
    
    if hasattr(model, 'head_bp'):
        if init_head_bias(model.head_bp, bp_bias):
            print("  Initialized BP head bias from class frequencies")
    
    if hasattr(model, 'head_cc'):
        if init_head_bias(model.head_cc, cc_bias):
            print("  Initialized CC head bias from class frequencies")


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(
    y_true: np.ndarray, 
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute multi-label classification metrics.
    """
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
    """
    Compute Fmax (maximum F1 over all thresholds).
    """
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


# =============================================================================
# Memory Tracker
# =============================================================================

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


# =============================================================================
# Enhanced Trainer with Loss Weighting and ASL
# =============================================================================

class EnhancedTrainer:
    """
    Enhanced trainer with:
    1. Ontology-aware loss weighting (MF=1.0, CC=0.7, BP=0.5)
    2. Asymmetric Loss (ASL)
    3. Class-prior bias initialization
    """
    
    # Ontology loss weights (as specified)
    LOSS_WEIGHT_MF = 1.0
    LOSS_WEIGHT_CC = 0.7
    LOSS_WEIGHT_BP = 0.5
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        checkpoint_dir: str = 'output_v3/checkpoints',
        use_amp: bool = False,
        use_edge_features: bool = True,
        # ASL settings (conservative)
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 2.0,
        asl_clip: float = 0.05
    ):
        self.config = config
        self.memory_config = memory_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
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
        
        # Asymmetric Loss for each ontology
        print(f"\nUsing Asymmetric Loss (ASL):")
        print(f"  gamma_pos={asl_gamma_pos}, gamma_neg={asl_gamma_neg}, clip={asl_clip}")
        
        self.criterion_mf = AsymmetricLoss(gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, clip=asl_clip)
        self.criterion_bp = AsymmetricLoss(gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, clip=asl_clip)
        self.criterion_cc = AsymmetricLoss(gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, clip=asl_clip)
        
        # Loss weights
        print(f"\nOntology loss weights:")
        print(f"  MF: {self.LOSS_WEIGHT_MF}")
        print(f"  CC: {self.LOSS_WEIGHT_CC}")
        print(f"  BP: {self.LOSS_WEIGHT_BP}")
        
        # Optimizer (AdamW as specified)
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
        
        # Mixed precision (optional)
        self.use_amp = use_amp and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # Memory tracking
        self.memory_tracker = MemoryTracker(self.device)
        
        # Edge features flag
        self.use_edge_features = use_edge_features
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_fmax = 0.0
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_metrics': [],
            'learning_rate': []
        }
        
        # Logging counters
        self.total_graphs_seen = 0
        self.total_batches_processed = 0
        self.oom_count = 0
        self.skipped_batches = 0
    
    def compute_weighted_loss(
        self,
        mf_logits: torch.Tensor,
        bp_logits: torch.Tensor,
        cc_logits: torch.Tensor,
        y_mf: torch.Tensor,
        y_bp: torch.Tensor,
        y_cc: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute ontology-weighted loss.
        
        loss = 1.0 * loss_mf + 0.7 * loss_cc + 0.5 * loss_bp
        """
        loss_mf = self.criterion_mf(mf_logits, y_mf)
        loss_bp = self.criterion_bp(bp_logits, y_bp)
        loss_cc = self.criterion_cc(cc_logits, y_cc)
        
        # Weighted combination
        total_loss = (
            self.LOSS_WEIGHT_MF * loss_mf +
            self.LOSS_WEIGHT_CC * loss_cc +
            self.LOSS_WEIGHT_BP * loss_bp
        )
        
        loss_dict = {
            'loss_mf': loss_mf.item(),
            'loss_bp': loss_bp.item(),
            'loss_cc': loss_cc.item(),
            'total_loss': total_loss.item()
        }
        
        return total_loss, loss_dict
    
    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch with gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        total_loss_mf = 0.0
        total_loss_bp = 0.0
        total_loss_cc = 0.0
        num_batches = 0
        graphs_this_epoch = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device)
                batch_graphs = batch.num_graphs if hasattr(batch, 'num_graphs') else batch.y_mf.shape[0]
                graphs_this_epoch += batch_graphs
                
                # Get edge_attr if available
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None and self.use_edge_features:
                    edge_attr = edge_attr.to(self.device)
                
                # Forward pass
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
                        
                        loss, loss_dict = self.compute_weighted_loss(
                            mf_logits, bp_logits, cc_logits,
                            batch.y_mf, batch.y_bp, batch.y_cc
                        )
                        loss = loss / self.config.gradient_accumulation_steps
                    
                    self.scaler.scale(loss).backward()
                else:
                    if self.use_edge_features and edge_attr is not None:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch, edge_attr
                        )
                    else:
                        mf_logits, bp_logits, cc_logits = self.model(
                            batch.x, batch.edge_index, batch.batch
                        )
                    
                    loss, loss_dict = self.compute_weighted_loss(
                        mf_logits, bp_logits, cc_logits,
                        batch.y_mf, batch.y_bp, batch.y_cc
                    )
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
                
                total_loss += loss_dict['total_loss']
                total_loss_mf += loss_dict['loss_mf']
                total_loss_bp += loss_dict['loss_bp']
                total_loss_cc += loss_dict['loss_cc']
                num_batches += 1
                
                # Update progress bar
                current_mem = self.memory_tracker.update()
                pbar.set_postfix({
                    'loss': f'{loss_dict["total_loss"]:.4f}',
                    'mem': f'{current_mem:.2f}GB'
                })
                
                # Periodic cache clearing
                if self.memory_config.clear_cache_every > 0 and batch_idx % self.memory_config.clear_cache_every == 0:
                    self.memory_tracker.clear_cache()
                    
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    self.oom_count += 1
                    self.skipped_batches += 1
                    print(f"\n[OOM #{self.oom_count}] Batch {batch_idx} skipped, clearing cache...")
                    self.memory_tracker.clear_cache()
                    self.optimizer.zero_grad()
                    continue
                else:
                    raise e
        
        # Update counters
        self.total_graphs_seen += graphs_this_epoch
        self.total_batches_processed += num_batches
        
        avg_losses = {
            'total': total_loss / max(num_batches, 1),
            'mf': total_loss_mf / max(num_batches, 1),
            'bp': total_loss_bp / max(num_batches, 1),
            'cc': total_loss_cc / max(num_batches, 1)
        }
        
        return avg_losses['total'], avg_losses
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        all_preds_mf, all_preds_bp, all_preds_cc = [], [], []
        all_labels_mf, all_labels_bp, all_labels_cc = [], [], []
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.epoch + 1} [Val]")
        
        for batch in pbar:
            try:
                batch = batch.to(self.device)
                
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
                
                loss, _ = self.compute_weighted_loss(
                    mf_logits, bp_logits, cc_logits,
                    batch.y_mf, batch.y_bp, batch.y_cc
                )
                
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
        
        # Per-ontology metrics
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
    
    def save_checkpoint(self, is_best: bool = False, is_best_fmax: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_fmax': self.best_val_fmax,
            'history': self.history,
            'config': {
                'learning_rate': self.config.learning_rate,
                'batch_size': self.config.batch_size,
                'weight_decay': self.config.weight_decay,
                'loss_weights': {
                    'mf': self.LOSS_WEIGHT_MF,
                    'cc': self.LOSS_WEIGHT_CC,
                    'bp': self.LOSS_WEIGHT_BP
                }
            }
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')
        
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / 'best_loss.pt')
            print(f"  Saved best model (val_loss: {self.best_val_loss:.4f})")
        
        if is_best_fmax:
            torch.save(checkpoint, self.checkpoint_dir / 'best_fmax.pt')
            print(f"  Saved best Fmax model (combined_fmax: {self.best_val_fmax:.4f})")
    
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
        self.best_val_fmax = checkpoint.get('best_val_fmax', 0.0)
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int, resume_from: Optional[str] = None):
        """Full training loop."""
        if resume_from and Path(resume_from).exists():
            self.load_checkpoint(resume_from)
        
        start_time = time.time()
        
        print(f"\n{'='*70}")
        print(f"Starting Enhanced Training (v3) for {num_epochs} epochs")
        print(f"Loss: MF×{self.LOSS_WEIGHT_MF} + CC×{self.LOSS_WEIGHT_CC} + BP×{self.LOSS_WEIGHT_BP}")
        print(f"{'='*70}\n")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_loss, train_losses = self.train_epoch()
            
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
            
            # Print results
            print(f"\n{'='*70}")
            print(f"Epoch {epoch + 1}/{num_epochs} | Time: {epoch_time:.1f}s | LR: {current_lr:.2e}")
            print(f"{'='*70}")
            print(f"  {'Metric':<12} {'Train':<10} {'Val':<10}")
            print(f"  {'-'*32}")
            print(f"  {'Loss':<12} {train_loss:<10.4f} {val_loss:<10.4f}")
            print(f"  {'Loss MF':<12} {train_losses['mf']:<10.4f}")
            print(f"  {'Loss BP':<12} {train_losses['bp']:<10.4f}")
            print(f"  {'Loss CC':<12} {train_losses['cc']:<10.4f}")
            print()
            
            # Per-ontology metrics
            print(f"  {'Ontology':<8} {'Fmax':<8} {'AUPRC':<8} {'Thresh':<8} {'PredMean':<10}")
            print(f"  {'-'*50}")
            for ont in ['mf', 'bp', 'cc']:
                fmax = val_metrics.get(f'{ont}_fmax', 0)
                auprc = val_metrics.get(f'{ont}_micro_auprc', 0)
                thresh = val_metrics.get(f'{ont}_best_thresh', 0.5)
                pred_mean = val_metrics.get(f'{ont}_pred_mean', 0)
                print(f"  {ont.upper():<8} {fmax:<8.4f} {auprc:<8.4f} {thresh:<8.2f} {pred_mean:<10.4f}")
            print(f"  {'-'*50}")
            print(f"  {'Combined':<8} {val_metrics['combined_fmax']:<8.4f} {val_metrics['combined_auprc']:<8.4f} {val_metrics.get('combined_best_thresh', 0.5):<8.2f}")
            
            # Memory info
            mem_stats = self.memory_tracker.get_stats()
            print(f"\n  GPU Memory: {mem_stats['allocated_gb']:.2f}GB allocated, {mem_stats['peak_gb']:.2f}GB peak")
            print(f"  Total graphs seen: {self.total_graphs_seen} | OOM events: {self.oom_count}")
            
            # Check improvements
            is_best_loss = val_loss < self.best_val_loss
            is_best_fmax = val_metrics['combined_fmax'] > self.best_val_fmax
            
            if is_best_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if is_best_fmax:
                self.best_val_fmax = val_metrics['combined_fmax']
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best_loss, is_best_fmax=is_best_fmax)
            
            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping after {epoch + 1} epochs")
                break
            
            self.memory_tracker.clear_cache()
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 60:.1f} minutes")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Best combined Fmax: {self.best_val_fmax:.4f}")
        
        # Save history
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


# =============================================================================
# Main Training Function
# =============================================================================

def train_model_v3(
    graphs_dir: str,
    annotation_file: str,
    output_dir: str = 'output_v3',
    batch_size: int = 4,
    hidden_channels: int = 128,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    gradient_accumulation: int = 8,
    resume_from: Optional[str] = None,
    max_nodes: int = 1000,
    max_edges: int = 20000,
    use_amp: bool = False,
    use_edge_features: bool = True,
    # ASL settings
    asl_gamma_pos: float = 0.0,
    asl_gamma_neg: float = 2.0,
    asl_clip: float = 0.05,
    # Bias initialization
    use_bias_init: bool = True
):
    """
    Enhanced training function (v3) with:
    - Ontology-aware loss weighting
    - Asymmetric Loss
    - Class-prior bias initialization
    
    All outputs are stored in output_v3/ to avoid overwriting existing results.
    """
    # Create output directories
    output_path = Path(output_dir)
    checkpoint_dir = output_path / 'checkpoints'
    logs_dir = output_path / 'logs'
    
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("Protein Function Prediction - Enhanced Training (v3)")
    print(f"{'='*70}")
    
    print("\n[ENHANCED SETTINGS]")
    print(f"  Output directory: {output_dir}")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation}")
    print(f"  Effective batch: {batch_size * gradient_accumulation}")
    print(f"  ASL: gamma_pos={asl_gamma_pos}, gamma_neg={asl_gamma_neg}, clip={asl_clip}")
    print(f"  Loss weights: MF=1.0, CC=0.7, BP=0.5")
    print(f"  Bias initialization: {use_bias_init}")
    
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
    
    # Create model
    print("\nCreating model...")
    
    if HAS_STABLE_MODEL:
        print("Using STABLE model architecture (GINEConv with edge features)")
        model = create_stable_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            hidden_channels=hidden_channels,
            edge_dim=32,
            num_layers=3,
            dropout=0.2,
            use_edge_features=use_edge_features
        )
    else:
        print("Using standard model architecture")
        model = create_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            hidden_channels=hidden_channels,
            lite=False
        )
    
    # Class-prior bias initialization
    if use_bias_init:
        print("\nInitializing biases from class frequencies...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        mf_freq, bp_freq, cc_freq = compute_class_frequencies(
            train_loader, num_mf, num_bp, num_cc, device
        )
        
        # Move model to device for initialization, then back
        model = model.to(device)
        initialize_bias_from_frequencies(model, mf_freq, bp_freq, cc_freq)
        model = model.cpu()  # Trainer will move it back
    
    # Create trainer
    trainer = EnhancedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=str(checkpoint_dir),
        use_amp=use_amp,
        use_edge_features=use_edge_features,
        asl_gamma_pos=asl_gamma_pos,
        asl_gamma_neg=asl_gamma_neg,
        asl_clip=asl_clip
    )
    
    # Print dataset statistics
    print(f"\n[DATASET STATISTICS]")
    print(f"  Total training graphs: {len(train_loader.dataset)}")
    print(f"  Total validation graphs: {len(val_loader.dataset)}")
    print(f"  Total test graphs: {len(test_loader.dataset)}")
    
    # Train
    history = trainer.train(num_epochs=num_epochs, resume_from=resume_from)
    
    # Final evaluation on test set
    print("\n" + "="*70)
    print("Final Evaluation on Test Set")
    print("="*70)
    
    trainer.val_loader = test_loader
    test_loss, test_metrics = trainer.validate()
    
    print(f"\n{'='*70}")
    print("TEST RESULTS")
    print(f"{'='*70}")
    print(f"\n  {'Ontology':<10} {'Fmax':<10} {'AUPRC':<10} {'Best Thresh':<12}")
    print(f"  {'-'*42}")
    print(f"  {'MF':<10} {test_metrics['mf_fmax']:<10.4f} {test_metrics['mf_micro_auprc']:<10.4f} {test_metrics['mf_best_thresh']:<12.2f}")
    print(f"  {'BP':<10} {test_metrics['bp_fmax']:<10.4f} {test_metrics['bp_micro_auprc']:<10.4f} {test_metrics['bp_best_thresh']:<12.2f}")
    print(f"  {'CC':<10} {test_metrics['cc_fmax']:<10.4f} {test_metrics['cc_micro_auprc']:<10.4f} {test_metrics['cc_best_thresh']:<12.2f}")
    print(f"  {'-'*42}")
    print(f"  {'Combined':<10} {test_metrics['combined_fmax']:<10.4f} {test_metrics['combined_auprc']:<10.4f} {test_metrics['combined_best_thresh']:<12.2f}")
    print(f"  Test Loss: {test_loss:.4f}")
    
    # Save test results
    def to_python(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        return obj
    
    test_results = {
        'test_loss': to_python(test_loss),
        'settings': {
            'asl_gamma_pos': asl_gamma_pos,
            'asl_gamma_neg': asl_gamma_neg,
            'asl_clip': asl_clip,
            'loss_weight_mf': 1.0,
            'loss_weight_cc': 0.7,
            'loss_weight_bp': 0.5,
            'use_bias_init': use_bias_init
        },
        **{k: to_python(v) for k, v in test_metrics.items()}
    }
    
    with open(checkpoint_dir / 'test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    
    # Save evaluation report
    report_path = output_path / 'evaluation_report.txt'
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Protein Function Prediction - Enhanced Training (v3) Results\n")
        f.write("="*70 + "\n\n")
        f.write("Settings:\n")
        f.write(f"  ASL: gamma_pos={asl_gamma_pos}, gamma_neg={asl_gamma_neg}, clip={asl_clip}\n")
        f.write(f"  Loss weights: MF=1.0, CC=0.7, BP=0.5\n")
        f.write(f"  Bias initialization: {use_bias_init}\n\n")
        f.write("Test Results:\n")
        f.write(f"  MF  - Fmax: {test_metrics['mf_fmax']:.4f}, AUPRC: {test_metrics['mf_micro_auprc']:.4f}, Threshold: {test_metrics['mf_best_thresh']:.2f}\n")
        f.write(f"  BP  - Fmax: {test_metrics['bp_fmax']:.4f}, AUPRC: {test_metrics['bp_micro_auprc']:.4f}, Threshold: {test_metrics['bp_best_thresh']:.2f}\n")
        f.write(f"  CC  - Fmax: {test_metrics['cc_fmax']:.4f}, AUPRC: {test_metrics['cc_micro_auprc']:.4f}, Threshold: {test_metrics['cc_best_thresh']:.2f}\n")
        f.write(f"  Combined - Fmax: {test_metrics['combined_fmax']:.4f}, AUPRC: {test_metrics['combined_auprc']:.4f}\n")
        f.write(f"\n  Test Loss: {test_loss:.4f}\n")
    
    print(f"\nResults saved to: {output_path}")
    
    return history, test_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced training for protein function prediction (v3)')
    parser.add_argument('--graphs-dir', type=str, default='output/graphs',
                        help='Directory with preprocessed graphs')
    parser.add_argument('--annotation-file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation file')
    parser.add_argument('--output-dir', type=str, default='output_v3',
                        help='Output directory (default: output_v3)')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size (default: 4)')
    parser.add_argument('--hidden-channels', type=int, default=128,
                        help='Hidden layer dimension')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--grad-accum', type=int, default=8,
                        help='Gradient accumulation steps (default: 8)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--max-nodes', type=int, default=1000,
                        help='Maximum nodes per graph')
    parser.add_argument('--max-edges', type=int, default=20000,
                        help='Maximum edges per graph')
    parser.add_argument('--use-amp', action='store_true',
                        help='Use AMP (disabled by default)')
    parser.add_argument('--no-edge-features', action='store_true',
                        help='Disable edge features')
    # ASL settings
    parser.add_argument('--asl-gamma-pos', type=float, default=0.0,
                        help='ASL gamma_pos (default: 0)')
    parser.add_argument('--asl-gamma-neg', type=float, default=2.0,
                        help='ASL gamma_neg (default: 2)')
    parser.add_argument('--asl-clip', type=float, default=0.05,
                        help='ASL clip (default: 0.05)')
    # Bias init
    parser.add_argument('--no-bias-init', action='store_true',
                        help='Disable class-prior bias initialization')
    
    args = parser.parse_args()
    
    train_model_v3(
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
        use_amp=args.use_amp,
        use_edge_features=not args.no_edge_features,
        asl_gamma_pos=args.asl_gamma_pos,
        asl_gamma_neg=args.asl_gamma_neg,
        asl_clip=args.asl_clip,
        use_bias_init=not args.no_bias_init
    )
