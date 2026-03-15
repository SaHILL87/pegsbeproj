"""
Training Script for v5 (Pretrained Embeddings)

This script is IDENTICAL to train_v2.py except:
1. Uses ProteinGNNv5 (model_v5.py) instead of StableProteinGNN
2. Uses graphs from output_v5/graphs_v5 (ESM-2 embeddings as node features)
3. Node feature dimension: 1280 instead of 20

ABSOLUTE CONSTRAINTS (from v5 spec):
❌ NO hyperparameter changes
❌ NO architecture changes (handled in model_v5.py)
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

Usage:
    python train_v5.py --graphs-dir output_v5/graphs_v5 --checkpoint-dir output_v5/checkpoints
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
from go_annotations import GOAnnotationParser
from model_v5 import ProteinGNNv5, create_v5_model, count_parameters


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


class TrainerV5:
    """
    Trainer for v5 model (IDENTICAL training protocol to train_v2.py).
    
    Changes from Trainer in train_v2.py:
    - Uses ProteinGNNv5 instead of StableProteinGNN
    - That's it. Everything else is IDENTICAL.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        checkpoint_dir: str = 'checkpoints',
        use_edge_features: bool = True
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
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions - PLAIN BCE (v5 spec: NO ASL)
        self.criterion_mf = nn.BCEWithLogitsLoss()
        self.criterion_bp = nn.BCEWithLogitsLoss()
        self.criterion_cc = nn.BCEWithLogitsLoss()
        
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
        
        # No AMP for stability (IDENTICAL to v2 defaults)
        self.use_amp = False
        self.scaler = None
        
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
        
        # Logging counters
        self.total_graphs_seen = 0
        self.total_batches_processed = 0
        self.oom_count = 0
        self.skipped_batches = 0
    
    def train_epoch(self) -> float:
        """Train for one epoch (IDENTICAL logic to train_v2.py)."""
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
                
                loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                loss_cc = self.criterion_cc(cc_logits, batch.y_cc)
                
                loss = (loss_mf + loss_bp + loss_cc) / 3
                loss = loss / self.config.gradient_accumulation_steps
                
                loss.backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                
                total_loss += loss.item() * self.config.gradient_accumulation_steps
                num_batches += 1
                
                current_mem = self.memory_tracker.update()
                pbar.set_postfix({
                    'loss': f'{loss.item() * self.config.gradient_accumulation_steps:.4f}',
                    'mem': f'{current_mem:.2f}GB'
                })
                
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
        
        self.total_graphs_seen += graphs_this_epoch
        self.total_batches_processed += num_batches
        
        return total_loss / max(num_batches, 1)
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate (IDENTICAL logic to train_v2.py)."""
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
        """Save checkpoint (IDENTICAL to train_v2.py)."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'model_config': self.model.config,
            'version': 'v5'
        }
        
        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')
        
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / 'best.pt')
            print(f"  Saved best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int, resume_from: Optional[str] = None):
        """Full training loop (IDENTICAL to train_v2.py)."""
        if resume_from and Path(resume_from).exists():
            self.load_checkpoint(resume_from)
        
        start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"Starting v5 training for {num_epochs} epochs")
        print(f"{'='*60}\n")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()
            
            train_loss = self.train_epoch()
            val_loss, val_metrics = self.validate()
            
            self.scheduler.step(val_loss)
            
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
            print()
            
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
            print(f"  {'Combined':<8} {val_metrics['combined_fmax']:<8.4f} {val_metrics['combined_micro_f1']:<8.4f}")
            
            mem_stats = self.memory_tracker.get_stats()
            print(f"\n  GPU Memory: {mem_stats['allocated_gb']:.2f}GB allocated, {mem_stats['peak_gb']:.2f}GB peak")
            print(f"  Total graphs seen: {self.total_graphs_seen} | OOM events: {self.oom_count}")
            
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            self.save_checkpoint(is_best=is_best)
            
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping after {epoch + 1} epochs")
                break
            
            self.memory_tracker.clear_cache()
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 60:.1f} minutes")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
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


def train_v5_model(
    graphs_dir: str = 'output_v5/graphs_v5',
    annotation_file: str = 'annotations/nrPDB-GO_2019.06.18_annot.tsv',
    checkpoint_dir: str = 'output_v5/checkpoints',
    # IDENTICAL hyperparameters to v2
    batch_size: int = 4,
    hidden_channels: int = 128,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    gradient_accumulation: int = 8,
    max_nodes: int = 1000,
    max_edges: int = 20000,
    # v5 specific
    embedding_dim: int = 1280,
    projection_dim: int = 128,
    resume_from: Optional[str] = None
):
    """
    Main training function for v5.
    
    ALL hyperparameters are IDENTICAL to v2:
    - batch_size: 4
    - gradient_accumulation: 8
    - effective batch: 32
    - learning_rate: 0.001
    - hidden_channels: 128
    - epochs: 100
    - early_stopping: 10
    """
    print(f"\n{'='*60}")
    print("Protein Function Prediction - v5 (Pretrained Embeddings)")
    print(f"{'='*60}")
    
    print("\n[V5 SETTINGS]")
    print(f"  Embedding model: ESM-2 (esm2_t33_650M_UR50D)")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Projection dim: {projection_dim}")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation}")
    print(f"  Effective batch: {batch_size * gradient_accumulation}")
    print(f"  Hidden channels: {hidden_channels}")
    print(f"  Learning rate: {learning_rate}")
    
    # Create configs (IDENTICAL to v2)
    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation,
        epochs=num_epochs
    )
    
    memory_config = MemoryConfig()
    
    # Create dataloaders
    print("\nLoading v5 graphs with ESM-2 embeddings...")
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
    
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    
    print(f"Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Create v5 model
    print("\nCreating v5 model (GINEConv with ESM-2 projection)...")
    model = create_v5_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        embedding_dim=embedding_dim,
        projection_dim=projection_dim,
        hidden_channels=hidden_channels,
        edge_dim=32,
        num_layers=3,
        dropout=0.2,
        use_edge_features=True
    )
    
    # Create trainer
    trainer = TrainerV5(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=checkpoint_dir,
        use_edge_features=True
    )
    
    # Train
    history = trainer.train(num_epochs=num_epochs, resume_from=resume_from)
    
    # Final evaluation on test set
    print("\nFinal evaluation on test set...")
    trainer.val_loader = test_loader
    test_loss, test_metrics = trainer.validate()
    
    print(f"\n{'='*60}")
    print("V5 TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Combined Fmax: {test_metrics['combined_fmax']:.4f}")
    print(f"  Combined AUPRC: {test_metrics['combined_auprc']:.4f}")
    print(f"  MF Fmax: {test_metrics['mf_fmax']:.4f}")
    print(f"  BP Fmax: {test_metrics['bp_fmax']:.4f}")
    print(f"  CC Fmax: {test_metrics['cc_fmax']:.4f}")
    
    # Save test results
    def to_python(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        return obj
    
    test_results = {
        'test_loss': to_python(test_loss),
        **{k: to_python(v) for k, v in test_metrics.items()},
        'model_version': 'v5',
        'embedding_model': 'esm2_t33_650M_UR50D',
        'embedding_dim': embedding_dim,
        'projection_dim': projection_dim
    }
    
    with open(Path(checkpoint_dir) / 'test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    
    return history, test_metrics


def compare_v2_v5():
    """
    Load and compare v2 and v5 test results.
    Prints comparison table and decision recommendation.
    """
    v2_results_path = Path('output/checkpoints/test_results.json')
    v5_results_path = Path('output_v5/checkpoints/test_results.json')
    
    if not v2_results_path.exists():
        print("ERROR: v2 test results not found!")
        return
    
    if not v5_results_path.exists():
        print("ERROR: v5 test results not found!")
        return
    
    with open(v2_results_path) as f:
        v2 = json.load(f)
    
    with open(v5_results_path) as f:
        v5 = json.load(f)
    
    print(f"\n{'='*70}")
    print("V2 vs V5 COMPARISON")
    print(f"{'='*70}")
    
    print(f"\n{'Metric':<20} {'v2 (one-hot)':<15} {'v5 (ESM-2)':<15} {'Δ':<10}")
    print(f"{'-'*60}")
    
    metrics = [
        ('MF Fmax', 'mf_fmax'),
        ('BP Fmax', 'bp_fmax'),
        ('CC Fmax', 'cc_fmax'),
        ('Combined Fmax', 'combined_fmax'),
        ('Combined AUPRC', 'combined_auprc'),
        ('Test Loss', 'test_loss')
    ]
    
    improvements = []
    
    for name, key in metrics:
        v2_val = v2.get(key, 0)
        v5_val = v5.get(key, 0)
        delta = v5_val - v2_val
        
        # For loss, lower is better
        if 'loss' in key.lower():
            delta_str = f"{delta:+.4f}" if delta < 0 else f"{delta:+.4f}"
        else:
            delta_str = f"{delta:+.4f}"
            improvements.append((name, delta))
        
        print(f"{name:<20} {v2_val:<15.4f} {v5_val:<15.4f} {delta_str:<10}")
    
    print(f"\n{'='*70}")
    print("DECISION")
    print(f"{'='*70}")
    
    # Decision criteria: MF or Combined Fmax improves by >= 0.03
    mf_improvement = v5.get('mf_fmax', 0) - v2.get('mf_fmax', 0)
    combined_improvement = v5.get('combined_fmax', 0) - v2.get('combined_fmax', 0)
    
    THRESHOLD = 0.03
    
    if mf_improvement >= THRESHOLD or combined_improvement >= THRESHOLD:
        print(f"\n✅ V5 ADOPTED as new benchmark!")
        print(f"   MF Fmax improvement: {mf_improvement:+.4f}")
        print(f"   Combined Fmax improvement: {combined_improvement:+.4f}")
        print(f"   Threshold for adoption: {THRESHOLD}")
        decision = "ADOPT_V5"
    else:
        print(f"\n❌ V5 does NOT meet adoption criteria.")
        print(f"   MF Fmax improvement: {mf_improvement:+.4f} (need >= {THRESHOLD})")
        print(f"   Combined Fmax improvement: {combined_improvement:+.4f} (need >= {THRESHOLD})")
        print(f"\n   CONCLUSION: Representation is no longer the bottleneck.")
        print(f"   RECOMMENDATION: Freeze v2 as final model.")
        decision = "FREEZE_V2"
    
    # Save comparison report
    report = {
        'v2_results': v2,
        'v5_results': v5,
        'improvements': {
            'mf_fmax': mf_improvement,
            'bp_fmax': v5.get('bp_fmax', 0) - v2.get('bp_fmax', 0),
            'cc_fmax': v5.get('cc_fmax', 0) - v2.get('cc_fmax', 0),
            'combined_fmax': combined_improvement
        },
        'adoption_threshold': THRESHOLD,
        'decision': decision,
        'timestamp': datetime.now().isoformat()
    }
    
    with open('output_v5/v5_comparison_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nComparison report saved to: output_v5/v5_comparison_report.json")
    
    return decision


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train v5 model with ESM-2 embeddings')
    parser.add_argument('--graphs-dir', type=str, default='output_v5/graphs_v5',
                        help='Directory with v5 graphs (ESM-2 embeddings)')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation file')
    parser.add_argument('--checkpoint-dir', type=str, default='output_v5/checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size (default: 4, same as v2)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs (default: 100, same as v2)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001, same as v2)')
    parser.add_argument('--grad-accum', type=int, default=8,
                        help='Gradient accumulation (default: 8, same as v2)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--compare', action='store_true',
                        help='Compare v2 and v5 results (run after training)')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_v2_v5()
    else:
        train_v5_model(
            graphs_dir=args.graphs_dir,
            annotation_file=args.annotation_file,
            checkpoint_dir=args.checkpoint_dir,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            gradient_accumulation=args.grad_accum,
            resume_from=args.resume
        )
