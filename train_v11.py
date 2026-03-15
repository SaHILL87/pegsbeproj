"""
Training Script for v11 (ESM2-Enhanced Inter-Chain Geometry Aware GNN)

v11 = v10 + ESM2 per-residue embeddings via gated fusion.

Changes from v10:
  1. Imports model_v11 (gated fusion model) and dataset_v11 (ESM2 loader)
  2. Passes esm_emb to model forward alongside chain_idx
  3. Logs ESM2 gate statistics for monitoring fusion balance
  4. Accepts --esm2-dir and --esm2-dim CLI arguments
  5. Fixes build_cooccurrence_embeddings call signature

Training Protocol (same as v10):
  - ClassBalancedAsymmetricLoss per ontology
  - Co-occurrence regularization
  - OneCycleLR scheduler
  - AMP + gradient checkpointing
  - Per-class threshold Fmax
  - Early stopping (patience=20)

8GB VRAM Configuration:
  Same as v10: batch_size=16, hidden=192, layers=4, heads=6
  ESM2 embeddings are pre-computed, loaded from disk → minimal VRAM overhead
  Per-batch ESM2 tensor: ~16 proteins × ~250 residues × 1280 floats ≈ 20 MB

Usage:
    python train_v11.py --graphs-dir output_v10/graphs_v10 --esm2-dir output_v11/esm2_embeddings
    python train_v11.py --graphs-dir output_v10/graphs_v10 --esm2-dir output_v11/esm2_embeddings --resume output_v11/checkpoints
    python train_v11.py --test-only --checkpoint-dir output_v11/checkpoints
    python train_v11.py --compare
"""

import gc
import json
import os
import time
import warnings

warnings.filterwarnings("ignore", message=".*torch-scatter.*")
warnings.filterwarnings("ignore", message=".*pynvml.*")
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*before.*optimizer.step.*")

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse.linalg import svds
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch_geometric.loader import DataLoader
from tqdm import tqdm

try:
    import pynvml
    _PYNVML_AVAILABLE = True
except Exception:
    pynvml = None
    _PYNVML_AVAILABLE = False

from config import TrainingConfig, MemoryConfig

# v11 imports
from dataset_v11 import get_dataloaders_v11, ESM2EmbeddingLoader
from model_v11 import (
    ProteinGNNv11,
    create_v11_model,
    count_parameters,
    count_layer_parameters,
    V11_NODE_DIM,
    V11_EDGE_DIM,
    V11_HIDDEN_DIM,
    V11_LAYERS,
    V11_HEADS,
    V11_ESM2_DIM,
)

# Reuse ALL training infrastructure from v9
from train_v9 import (
    build_cooccurrence_embeddings,
    propagate_annotations,
    ClassBalancedAsymmetricLoss,
    CooccurrenceRegularizer,
    compute_metrics,
    compute_fmax,
    compute_fmax_perclass,
    MemoryTracker,
    GPUStats,
)


# ════════════════════════════════════════════════════════════════
#  TRAINER V11 (extends v10 with ESM2 support)
# ════════════════════════════════════════════════════════════════
class TrainerV11:
    """
    Trainer for v11 model.

    Differences from v10:
      1. _model_forward passes esm_emb from batch to model
      2. Logs ESM2 gate statistics
      3. ESM2 coverage tracking (% of batches with ESM2)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        checkpoint_dir: str = 'checkpoints',
        class_counts_mf=None,
        class_counts_bp=None,
        class_counts_cc=None,
        annotations_mf=None,
        annotations_bp=None,
        annotations_cc=None,
        go_list_mf=None,
        go_list_bp=None,
        go_list_cc=None,
        use_cooc_reg: bool = True,
        cooc_reg_weight: float = 0.1,
        use_amp: bool = True,
    ):
        self.config = config
        self.memory_config = memory_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        self.use_amp = use_amp

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB)")
            # Cap GPU memory at 95% to force proper CUDA OOM errors
            # instead of silent Windows process termination.
            try:
                torch.cuda.set_per_process_memory_fraction(0.95)
            except Exception:
                pass  # Not supported on all PyTorch/CUDA versions

        self.model = model.to(self.device)
        print(f"Model parameters: {count_parameters(self.model):,}")

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Loss functions (same as v9/v10)
        if class_counts_mf is not None:
            self.criterion_mf = ClassBalancedAsymmetricLoss(class_counts_mf).to(self.device)
        else:
            self.criterion_mf = nn.BCEWithLogitsLoss()

        if class_counts_bp is not None:
            self.criterion_bp = ClassBalancedAsymmetricLoss(class_counts_bp).to(self.device)
        else:
            self.criterion_bp = nn.BCEWithLogitsLoss()

        if class_counts_cc is not None:
            self.criterion_cc = ClassBalancedAsymmetricLoss(class_counts_cc).to(self.device)
        else:
            self.criterion_cc = nn.BCEWithLogitsLoss()

        # Co-occurrence regularizers
        self.cooc_reg_mf = None
        self.cooc_reg_bp = None
        self.cooc_reg_cc = None

        if use_cooc_reg:
            if annotations_mf and go_list_mf:
                self.cooc_reg_mf = CooccurrenceRegularizer(
                    annotations_mf, go_list_mf, weight=cooc_reg_weight
                ).to(self.device)
            if annotations_bp and go_list_bp:
                self.cooc_reg_bp = CooccurrenceRegularizer(
                    annotations_bp, go_list_bp, weight=cooc_reg_weight
                ).to(self.device)
            if annotations_cc and go_list_cc:
                self.cooc_reg_cc = CooccurrenceRegularizer(
                    annotations_cc, go_list_cc, weight=cooc_reg_weight
                ).to(self.device)

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # OneCycleLR scheduler
        steps_per_epoch = max(len(train_loader) // config.gradient_accumulation_steps, 1)
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            epochs=config.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.1,
            anneal_strategy='cos',
            last_epoch=-1
        )
        self._scheduler_stepped = False

        # AMP scaler
        self.scaler = GradScaler('cuda') if use_amp else None

        # Memory tracking
        self.memory_tracker = MemoryTracker(self.device)
        self.gpu_stats = GPUStats(self.device)

        # Training state
        self.epoch = 0
        self.best_val_fmax = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_fmax_global': [],
            'val_fmax_perclass': [],
            'val_metrics': [],
            'learning_rate': [],
            'gpu_stats': [],
            'esm2_coverage': [],   # NEW: ESM2 batch coverage per epoch
            'esm2_gate_stats': [],  # NEW: gate statistics per epoch
        }

        self.thresholds_mf = None
        self.thresholds_bp = None
        self.thresholds_cc = None

        # ESM2 tracking
        self._esm_batches = 0
        self._total_batches = 0

    def _model_forward(self, batch, edge_attr):
        """
        Model forward pass with chain_idx + ESM2 support (v11).
        """
        chain_idx = getattr(batch, 'chain_idx', None)
        if chain_idx is not None:
            chain_idx = chain_idx.to(self.device, non_blocking=True)

        # Get ESM2 embeddings (NEW in v11)
        esm_emb = getattr(batch, 'esm_emb', None)
        if esm_emb is not None:
            esm_emb = esm_emb.to(self.device, non_blocking=True)
            self._esm_batches += 1
        self._total_batches += 1

        return self.model(
            batch.x, batch.edge_index, batch.batch, edge_attr,
            chain_idx=chain_idx,
            esm_emb=esm_emb,
        )

    def train_epoch(self) -> float:
        """Train one epoch with AMP, chain_idx, and ESM2."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad(set_to_none=True)
        accum_steps = self.config.gradient_accumulation_steps

        # Reset ESM2 tracking
        self._esm_batches = 0
        self._total_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")

        for batch_idx, batch in enumerate(pbar):
            try:
                batch = batch.to(self.device, non_blocking=True)
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None:
                    edge_attr = edge_attr.to(self.device, non_blocking=True)

                if self.device.type == 'cuda':
                    torch.cuda.current_stream().synchronize()

                if self.use_amp:
                    with autocast('cuda', dtype=torch.float16):
                        mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)

                        loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                        loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                        loss_cc = self.criterion_cc(cc_logits, batch.y_cc)

                        loss = (loss_mf + loss_bp + loss_cc) / 3.0

                        if self.cooc_reg_mf is not None:
                            loss = loss + self.cooc_reg_mf(mf_logits)
                        if self.cooc_reg_bp is not None:
                            loss = loss + self.cooc_reg_bp(bp_logits)
                        if self.cooc_reg_cc is not None:
                            loss = loss + self.cooc_reg_cc(cc_logits)

                        # Label embedding regularization
                        if hasattr(self.model, 'get_embedding_regularization_loss'):
                            emb_reg = self.model.get_embedding_regularization_loss()
                            loss = loss + 0.001 * emb_reg

                        loss = loss / accum_steps

                    self.scaler.scale(loss).backward()
                else:
                    mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)

                    loss_mf = self.criterion_mf(mf_logits, batch.y_mf)
                    loss_bp = self.criterion_bp(bp_logits, batch.y_bp)
                    loss_cc = self.criterion_cc(cc_logits, batch.y_cc)

                    loss = (loss_mf + loss_bp + loss_cc) / 3.0

                    if hasattr(self.model, 'get_embedding_regularization_loss'):
                        emb_reg = self.model.get_embedding_regularization_loss()
                        loss = loss + 0.001 * emb_reg

                    loss = loss / accum_steps
                    loss.backward()

                total_loss += loss.item() * accum_steps
                num_batches += 1

                if (batch_idx + 1) % accum_steps == 0:
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.optimizer.step()

                    self.optimizer.zero_grad(set_to_none=True)
                    self._scheduler_stepped = True
                    self.scheduler.step()

                self.memory_tracker.update()
                esm_pct = 100 * self._esm_batches / max(1, self._total_batches)
                pbar.set_postfix({
                    'loss': total_loss / num_batches,
                    'lr': self.optimizer.param_groups[0]['lr'],
                    'esm': f'{esm_pct:.0f}%',
                })

            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"\nOOM at batch {batch_idx}, skipping...")
                    self.memory_tracker.clear_cache()
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                raise

        if num_batches % accum_steps != 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self) -> Dict:
        """Validate with both global and per-class Fmax."""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []

        for batch_idx, batch in enumerate(tqdm(self.val_loader, desc=f"Epoch {self.epoch + 1} [Val]")):
            try:
                batch = batch.to(self.device, non_blocking=True)
                edge_attr = getattr(batch, 'edge_attr', None)
                if edge_attr is not None:
                    edge_attr = edge_attr.to(self.device, non_blocking=True)

                if self.use_amp:
                    with autocast('cuda', dtype=torch.float16):
                        mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)
                else:
                    mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)

                loss_mf = F.binary_cross_entropy_with_logits(mf_logits.float(), batch.y_mf)
                loss_bp = F.binary_cross_entropy_with_logits(bp_logits.float(), batch.y_bp)
                loss_cc = F.binary_cross_entropy_with_logits(cc_logits.float(), batch.y_cc)

                loss = (loss_mf + loss_bp + loss_cc) / 3.0
                total_loss += loss.item()
                num_batches += 1

                all_mf_preds.append(torch.sigmoid(mf_logits.float()).cpu().numpy())
                all_bp_preds.append(torch.sigmoid(bp_logits.float()).cpu().numpy())
                all_cc_preds.append(torch.sigmoid(cc_logits.float()).cpu().numpy())

                all_mf_labels.append(batch.y_mf.cpu().numpy())
                all_bp_labels.append(batch.y_bp.cpu().numpy())
                all_cc_labels.append(batch.y_cc.cpu().numpy())

                del mf_logits, bp_logits, cc_logits
                del loss_mf, loss_bp, loss_cc, loss
                del batch, edge_attr

            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"\n  [Val] OOM at batch {batch_idx}, clearing cache...")
                    self.memory_tracker.clear_cache()
                    continue
                raise

        avg_loss = total_loss / max(num_batches, 1)

        mf_preds = np.concatenate(all_mf_preds, axis=0)
        bp_preds = np.concatenate(all_bp_preds, axis=0)
        cc_preds = np.concatenate(all_cc_preds, axis=0)

        mf_labels = np.concatenate(all_mf_labels, axis=0)
        bp_labels = np.concatenate(all_bp_labels, axis=0)
        cc_labels = np.concatenate(all_cc_labels, axis=0)

        # Global threshold Fmax
        mf_fmax_g, _ = compute_fmax(mf_labels, mf_preds)
        bp_fmax_g, _ = compute_fmax(bp_labels, bp_preds)
        cc_fmax_g, _ = compute_fmax(cc_labels, cc_preds)

        # Per-class threshold Fmax
        mf_fmax_pc, mf_thresholds, mf_pr, mf_rc = compute_fmax_perclass(mf_labels, mf_preds)
        bp_fmax_pc, bp_thresholds, bp_pr, bp_rc = compute_fmax_perclass(bp_labels, bp_preds)
        cc_fmax_pc, cc_thresholds, cc_pr, cc_rc = compute_fmax_perclass(cc_labels, cc_preds)

        self.thresholds_mf = mf_thresholds
        self.thresholds_bp = bp_thresholds
        self.thresholds_cc = cc_thresholds

        mf_metrics = compute_metrics(mf_labels, mf_preds)
        bp_metrics = compute_metrics(bp_labels, bp_preds)
        cc_metrics = compute_metrics(cc_labels, cc_preds)

        mf_metrics.update({'fmax_global': mf_fmax_g, 'fmax_perclass': mf_fmax_pc,
                           'precision_pc': mf_pr, 'recall_pc': mf_rc})
        bp_metrics.update({'fmax_global': bp_fmax_g, 'fmax_perclass': bp_fmax_pc,
                           'precision_pc': bp_pr, 'recall_pc': bp_rc})
        cc_metrics.update({'fmax_global': cc_fmax_g, 'fmax_perclass': cc_fmax_pc,
                           'precision_pc': cc_pr, 'recall_pc': cc_rc})

        combined_fmax_pc = (mf_fmax_pc + bp_fmax_pc + cc_fmax_pc) / 3.0

        return {
            'loss': avg_loss,
            'mf': mf_metrics,
            'bp': bp_metrics,
            'cc': cc_metrics,
            'fmax_global': (mf_fmax_g + bp_fmax_g + cc_fmax_g) / 3.0,
            'fmax_perclass': combined_fmax_pc,
        }

    def save_checkpoint(self, is_best: bool = False):
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'best_val_fmax': self.best_val_fmax,
            'best_epoch': self.best_epoch,
            'history': self.history,
            'model_config': self.model.config,
            'thresholds_mf': self.thresholds_mf.tolist() if self.thresholds_mf is not None else None,
            'thresholds_bp': self.thresholds_bp.tolist() if self.thresholds_bp is not None else None,
            'thresholds_cc': self.thresholds_cc.tolist() if self.thresholds_cc is not None else None,
        }

        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')

        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / 'best.pt')
            print(f"  → Saved best model (Fmax_pc: {self.best_val_fmax:.4f})")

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
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        self.epoch = checkpoint['epoch']
        self.best_val_fmax = checkpoint.get('best_val_fmax', 0.0)
        self.best_epoch = checkpoint.get('best_epoch', 0)
        self.history = checkpoint.get('history', self.history)

        # Ensure new history keys exist
        if 'esm2_coverage' not in self.history:
            self.history['esm2_coverage'] = []
        if 'esm2_gate_stats' not in self.history:
            self.history['esm2_gate_stats'] = []

        if checkpoint.get('thresholds_mf'):
            self.thresholds_mf = np.array(checkpoint['thresholds_mf'])
        if checkpoint.get('thresholds_bp'):
            self.thresholds_bp = np.array(checkpoint['thresholds_bp'])
        if checkpoint.get('thresholds_cc'):
            self.thresholds_cc = np.array(checkpoint['thresholds_cc'])

        if num_epochs is not None and num_epochs > self.epoch:
            remaining_epochs = num_epochs - self.epoch
            steps_per_epoch = max(len(self.train_loader) // self.config.gradient_accumulation_steps, 1)
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                epochs=remaining_epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.1,
                anneal_strategy='cos',
                last_epoch=-1
            )
            print(f"Loaded checkpoint from epoch {self.epoch}")
            print(f"Reinitialized scheduler for {remaining_epochs} remaining epochs")
        else:
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                try:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                except Exception:
                    pass
            print(f"Loaded checkpoint from epoch {self.epoch}")

        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

    def train(self, num_epochs: int):
        """Full training loop."""
        print(f"\n{'='*70}")
        print("Starting v11 Training (ESM2-Enhanced Inter-Chain Geometry Aware)")
        print(f"{'='*70}")
        print(f"  Architecture: Dual-Conv (GCN + GATv2) × {self.model.config['n_layers']}")
        print(f"  Hidden dim: {self.model.config['hidden']}")
        print(f"  GAT heads: {self.model.config['heads']}")
        print(f"  Chain embedding: {self.model.config['chain_emb_dim']}-dim")
        print(f"  ESM2 dim: {self.model.config['esm_dim']}")
        print(f"  ESM2 fusion: Gated (learned per-node)")
        print(f"  Max chains: {self.model.config['max_chains']}")
        print(f"  Triple pooling: Gated + Mean + Max")
        print(f"  Label embeddings: {self.model.use_label_embed}")
        print(f"  AMP: {self.use_amp}")
        print(f"  Gradient checkpointing: {self.model.use_gradient_checkpointing}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"  Effective batch: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Early stopping: {self.config.early_stopping_patience}")
        print(f"{'='*70}\n")

        start_time = time.time()

        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            self.memory_tracker.reset_peak()

            train_loss = self.train_epoch()

            # ── Critical: free system RAM + GPU memory before validation ──
            # The train dataset caches up to 200 graphs with ESM2 embeddings
            # (~260 MB) plus batch file caches (~150-600 MB).  Clearing
            # these before validation prevents system RAM exhaustion which
            # causes Windows to silently kill the process.
            self.train_loader.dataset._cache.clear()
            self.train_loader.dataset._batch_cache.clear()
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated() / (1024**3)
                reserved = torch.cuda.memory_reserved() / (1024**3)
                print(f"  [Pre-val] GPU: {allocated:.2f} GB alloc, {reserved:.2f} GB reserved")

            val_results = self.validate()

            # Clear val caches too (no longer needed until next epoch)
            self.val_loader.dataset._cache.clear()
            self.val_loader.dataset._batch_cache.clear()

            val_fmax = val_results['fmax_perclass']

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_results['loss'])
            self.history['val_fmax_global'].append(val_results['fmax_global'])
            self.history['val_fmax_perclass'].append(val_fmax)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.history['val_metrics'].append({
                'mf': val_results['mf'],
                'bp': val_results['bp'],
                'cc': val_results['cc']
            })

            # ESM2 tracking (NEW in v11)
            esm_coverage = self._esm_batches / max(1, self._total_batches)
            self.history['esm2_coverage'].append(esm_coverage)

            gate_stats = self.model.get_esm_gate_stats() if hasattr(self.model, 'get_esm_gate_stats') else {}
            self.history['esm2_gate_stats'].append(gate_stats)

            memory_stats = self.memory_tracker.get_stats()
            gpu_stats = self.gpu_stats.get_stats()
            self.history['gpu_stats'].append({
                'memory': memory_stats,
                'utilization': gpu_stats
            })

            is_best = val_fmax > self.best_val_fmax
            if is_best:
                self.best_val_fmax = val_fmax
                self.best_epoch = epoch + 1
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_results['loss']:.4f}")
            print(f"  --- Global Threshold Fmax ---")
            print(f"  MF: {val_results['mf']['fmax_global']:.4f}  "
                  f"BP: {val_results['bp']['fmax_global']:.4f}  "
                  f"CC: {val_results['cc']['fmax_global']:.4f}  "
                  f"Avg: {val_results['fmax_global']:.4f}")
            print(f"  --- Per-Class Threshold Fmax ---")
            print(f"  MF: {val_results['mf']['fmax_perclass']:.4f}  "
                  f"BP: {val_results['bp']['fmax_perclass']:.4f}  "
                  f"CC: {val_results['cc']['fmax_perclass']:.4f}  "
                  f"Avg: {val_fmax:.4f} {'(best)' if is_best else ''}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Patience: {self.patience_counter}/{self.config.early_stopping_patience}")
            print(f"  ESM2 coverage: {100*esm_coverage:.1f}% of batches")
            if gate_stats:
                print(f"  ESM2 gate stats: scale={gate_stats.get('esm_scale', 0):.3f}, "
                      f"bias_mean={gate_stats.get('gate_bias_mean', 0):.3f}")

            if memory_stats['peak_gb'] > 0:
                print(f"  VRAM (GB): alloc={memory_stats['allocated_gb']:.2f}, "
                      f"reserved={memory_stats['reserved_gb']:.2f}, "
                      f"peak={memory_stats['peak_gb']:.2f}")

            if gpu_stats['gpu_util_percent'] >= 0:
                print(f"  GPU: {gpu_stats['gpu_util_percent']:.0f}% | "
                      f"VRAM: {gpu_stats['mem_used_gb']:.2f}/{gpu_stats['mem_total_gb']:.2f} GB | "
                      f"Temp: {gpu_stats['temperature_c']:.0f}°C | "
                      f"Power: {gpu_stats['power_w']:.0f} W")

            self.save_checkpoint(is_best=is_best)

            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

            self.memory_tracker.clear_cache()

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"Training completed in {total_time/60:.1f} minutes")
        print(f"Best validation Fmax (per-class): {self.best_val_fmax:.4f} @ epoch {self.best_epoch}")
        print(f"{'='*70}")

        return self.history

    @torch.no_grad()
    def test(self, test_loader) -> Dict:
        """Evaluate on test set."""
        self.model.eval()

        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []
        esm_batches = 0
        total_batches = 0

        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
            batch = batch.to(self.device, non_blocking=True)
            edge_attr = getattr(batch, 'edge_attr', None)
            if edge_attr is not None:
                edge_attr = edge_attr.to(self.device, non_blocking=True)

            # Track ESM2 in test
            has_esm = getattr(batch, 'esm_emb', None) is not None
            if has_esm:
                esm_batches += 1
            total_batches += 1

            if self.use_amp:
                with autocast('cuda', dtype=torch.float16):
                    mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)
            else:
                mf_logits, bp_logits, cc_logits = self._model_forward(batch, edge_attr)

            all_mf_preds.append(torch.sigmoid(mf_logits.float()).cpu().numpy())
            all_bp_preds.append(torch.sigmoid(bp_logits.float()).cpu().numpy())
            all_cc_preds.append(torch.sigmoid(cc_logits.float()).cpu().numpy())

            all_mf_labels.append(batch.y_mf.cpu().numpy())
            all_bp_labels.append(batch.y_bp.cpu().numpy())
            all_cc_labels.append(batch.y_cc.cpu().numpy())

            del mf_logits, bp_logits, cc_logits, batch, edge_attr

        mf_preds = np.concatenate(all_mf_preds, axis=0)
        bp_preds = np.concatenate(all_bp_preds, axis=0)
        cc_preds = np.concatenate(all_cc_preds, axis=0)

        mf_labels = np.concatenate(all_mf_labels, axis=0)
        bp_labels = np.concatenate(all_bp_labels, axis=0)
        cc_labels = np.concatenate(all_cc_labels, axis=0)

        mf_metrics = compute_metrics(mf_labels, mf_preds)
        bp_metrics = compute_metrics(bp_labels, bp_preds)
        cc_metrics = compute_metrics(cc_labels, cc_preds)

        mf_metrics['fmax_global'], mf_metrics['threshold_global'] = compute_fmax(mf_labels, mf_preds)
        bp_metrics['fmax_global'], bp_metrics['threshold_global'] = compute_fmax(bp_labels, bp_preds)
        cc_metrics['fmax_global'], cc_metrics['threshold_global'] = compute_fmax(cc_labels, cc_preds)

        mf_fmax_pc, mf_thresholds, mf_pr, mf_rc = compute_fmax_perclass(mf_labels, mf_preds)
        bp_fmax_pc, bp_thresholds, bp_pr, bp_rc = compute_fmax_perclass(bp_labels, bp_preds)
        cc_fmax_pc, cc_thresholds, cc_pr, cc_rc = compute_fmax_perclass(cc_labels, cc_preds)

        mf_metrics.update({'fmax_perclass': mf_fmax_pc, 'precision_pc': mf_pr, 'recall_pc': mf_rc})
        bp_metrics.update({'fmax_perclass': bp_fmax_pc, 'precision_pc': bp_pr, 'recall_pc': bp_rc})
        cc_metrics.update({'fmax_perclass': cc_fmax_pc, 'precision_pc': cc_pr, 'recall_pc': cc_rc})

        combined_global = (mf_metrics['fmax_global'] + bp_metrics['fmax_global'] + cc_metrics['fmax_global']) / 3.0
        combined_perclass = (mf_fmax_pc + bp_fmax_pc + cc_fmax_pc) / 3.0

        esm_test_coverage = esm_batches / max(1, total_batches)

        results = {
            'mf': mf_metrics,
            'bp': bp_metrics,
            'cc': cc_metrics,
            'combined_fmax_global': combined_global,
            'combined_fmax_perclass': combined_perclass,
            'model_version': 'v11',
            'architecture': 'ESM2-Enhanced Inter-Chain Geometry Aware (Dual-Conv + Chain Embedding + ESM2 Gated Fusion)',
            'best_epoch': self.best_epoch,
            'esm2_test_coverage': esm_test_coverage,
            'esm2_dim': self.model.config.get('esm_dim', 0),
            'innovations': [
                'esm2_per_residue_embeddings',
                'gated_fusion_esm2_handcrafted',
                'multi_chain_graph_per_pdb',
                'inter_chain_edges',
                'learned_chain_embedding',
                'neighbor_hard_cap',
                'co-occurrence_label_embeddings',
                'dual_conv_blocks',
                'triple_pooling',
                'per-class_threshold_fmax',
                'class_balanced_asymmetric_loss',
                'co-occurrence_regularization',
                'amp_training',
                'gradient_checkpointing'
            ]
        }

        print(f"\n{'='*70}")
        print("TEST RESULTS (v11 - ESM2-Enhanced Inter-Chain Geometry Aware)")
        print(f"{'='*70}")
        print(f"Architecture: Dual-Conv (GCN + GATv2) × {self.model.config['n_layers']} + "
              f"Chain Emb ({self.model.config['chain_emb_dim']}-d) + "
              f"ESM2 ({self.model.config['esm_dim']}-d)")
        print(f"ESM2 test coverage: {100*esm_test_coverage:.1f}%")
        print(f"")
        print(f"--- Global Threshold Fmax ---")
        print(f"MF: {mf_metrics['fmax_global']:.4f}  AUPRC: {mf_metrics['micro_auprc']:.4f}")
        print(f"BP: {bp_metrics['fmax_global']:.4f}  AUPRC: {bp_metrics['micro_auprc']:.4f}")
        print(f"CC: {cc_metrics['fmax_global']:.4f}  AUPRC: {cc_metrics['micro_auprc']:.4f}")
        print(f"Combined: {combined_global:.4f}")
        print(f"")
        print(f"--- Per-Class Threshold Fmax ---")
        print(f"MF: {mf_fmax_pc:.4f}  P: {mf_pr:.4f}  R: {mf_rc:.4f}")
        print(f"BP: {bp_fmax_pc:.4f}  P: {bp_pr:.4f}  R: {bp_rc:.4f}")
        print(f"CC: {cc_fmax_pc:.4f}  P: {cc_pr:.4f}  R: {cc_rc:.4f}")
        print(f"Combined: {combined_perclass:.4f}")
        print(f"{'='*70}")

        return results


def compare_with_baselines(v11_results_path: str):
    """Compare v11 with previous versions."""
    print(f"\n{'='*70}")
    print("COMPARISON: v11 vs Previous Versions")
    print(f"{'='*70}")

    with open(v11_results_path, 'r') as f:
        v11_results = json.load(f)

    versions = {}
    paths = {
        'v7': 'output_v7/checkpoints/test_results.json',
        'v9': 'output_v9/checkpoints/test_results.json',
        'v10': 'output_v10/checkpoints/test_results.json',
    }

    for version, path in paths.items():
        if Path(path).exists():
            with open(path, 'r') as f:
                versions[version] = json.load(f)

    print(f"\n{'':16}", end="")
    for v in versions.keys():
        print(f"{v:>12}", end="")
    print(f"{'v11':>12}")
    print("-" * (16 + 12 * (len(versions) + 1)))

    for ont in ['mf', 'bp', 'cc']:
        print(f"{ont.upper():12} Fmax: ", end="")

        for v in versions.keys():
            fmax = versions[v].get(ont, {}).get('fmax_perclass',
                   versions[v].get(ont, {}).get('fmax', 0))
            print(f"{float(fmax):>12.4f}", end="")

        v11_fmax = v11_results.get(ont, {}).get('fmax_perclass', 0)
        print(f"{float(v11_fmax):>12.4f}")

    # Combined
    print(f"\n{'Combined':12}      ", end="")
    for v in versions.keys():
        res = versions[v]
        vals = []
        for ont in ['mf', 'bp', 'cc']:
            f = res.get(ont, {}).get('fmax_perclass', res.get(ont, {}).get('fmax', 0))
            vals.append(float(f))
        print(f"{np.mean(vals):>12.4f}", end="")
    print(f"{float(v11_results.get('combined_fmax_perclass', 0)):>12.4f}")

    print(f"\n{'='*70}")


def main():
    """Main training entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='v11 Training - ESM2-Enhanced Inter-Chain Geometry Aware')
    parser.add_argument('--graphs-dir', type=str, default='output_v10/graphs_v10',
                        help='Directory with v10 graph files (reused)')
    parser.add_argument('--esm2-dir', type=str, default='output_v11/esm2_embeddings',
                        help='Directory with ESM2 embedding files')
    parser.add_argument('--esm2-dim', type=int, default=V11_ESM2_DIM,
                        help=f'ESM2 embedding dimension (default: {V11_ESM2_DIM})')
    parser.add_argument('--checkpoint-dir', type=str, default='output_v11/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--accum-steps', type=int, default=1)
    parser.add_argument('--vram-gb', type=float, default=8.0)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--no-label-embed', action='store_true')
    parser.add_argument('--no-cooc-reg', action='store_true')
    parser.add_argument('--no-amp', action='store_true')

    args = parser.parse_args()

    if args.compare:
        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        if results_path.exists():
            compare_with_baselines(str(results_path))
        else:
            print(f"Error: Test results not found at {results_path}")
        return

    # VRAM-based batch size (same as v10)
    if args.vram_gb >= 8.0:
        batch_size = args.batch_size if args.batch_size else 16
        accum_steps = args.accum_steps if args.accum_steps else 1
    elif args.vram_gb >= 6.0:
        batch_size = 12
        accum_steps = 1
    else:
        batch_size = 8
        accum_steps = 2

    num_workers = args.num_workers

    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        epochs=args.epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=accum_steps
    )

    memory_config = MemoryConfig(
        max_batch_memory_mb=3000.0,
        clear_cache_every=50
    )

    # Get dataloaders (v11 adds ESM2 support)
    print("Creating v11 data loaders (v10 graphs + ESM2 embeddings)...")
    eval_batch_size = max(batch_size // 2, 1)
    train_loader, val_loader, test_loader, train_dataset, esm2_loader = get_dataloaders_v11(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        esm2_dir=args.esm2_dir,
        esm2_dim=args.esm2_dim,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )
    print(f"  Batch size: {batch_size} (eval: {eval_batch_size}), num_workers: {num_workers}")
    print(f"  Train: {len(train_loader.dataset)} samples")
    print(f"  Val: {len(val_loader.dataset)} samples")
    print(f"  Test: {len(test_loader.dataset)} samples")
    print(f"  MF: {train_dataset.num_mf}, BP: {train_dataset.num_bp}, CC: {train_dataset.num_cc}")
    if esm2_loader:
        print(f"  ESM2: dim={esm2_loader.esm_dim}, available={esm2_loader.available}")
    else:
        print(f"  ESM2: NOT AVAILABLE (running in v10 fallback mode)")

    # Determine ESM2 dim (from loader or args)
    esm_dim = esm2_loader.esm_dim if esm2_loader else args.esm2_dim

    # Create v11 model
    model = create_v11_model(
        n_mf=train_dataset.num_mf,
        n_bp=train_dataset.num_bp,
        n_cc=train_dataset.num_cc,
        vram_gb=args.vram_gb,
        esm_dim=esm_dim,
        use_label_embed=not args.no_label_embed,
    )

    print(f"\nModel configuration (v11):")
    for k, v in model.config.items():
        print(f"  {k}: {v}")
    print(f"Total parameters: {count_parameters(model):,}")

    print(f"\nParameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        pct = 100.0 * count / count_parameters(model)
        print(f"  {name}: {count:,} ({pct:.1f}%)")

    # Build co-occurrence embeddings for regularization
    # FIX: Correct call signature (was broken in v10 pipeline)
    cooc_annotations = train_dataset.parser.annotations  # Dict[str, Dict[str, List[str]]]
    annotations_mf = {gid: annot.get('mf', []) for gid, annot in cooc_annotations.items()}
    annotations_bp = {gid: annot.get('bp', []) for gid, annot in cooc_annotations.items()}
    annotations_cc = {gid: annot.get('cc', []) for gid, annot in cooc_annotations.items()}

    trainer = TrainerV11(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=args.checkpoint_dir if not args.resume else args.resume,
        annotations_mf=annotations_mf,
        annotations_bp=annotations_bp,
        annotations_cc=annotations_cc,
        go_list_mf=train_dataset.parser.mf_terms,
        go_list_bp=train_dataset.parser.bp_terms,
        go_list_cc=train_dataset.parser.cc_terms,
        use_cooc_reg=not args.no_cooc_reg,
        use_amp=not args.no_amp,
    )

    if args.resume:
        latest_ck = Path(args.resume) / 'latest.pt'
        if latest_ck.exists():
            print(f"\n>>> Resuming from {latest_ck}")
            trainer.load_checkpoint(str(latest_ck), num_epochs=args.epochs)

    if args.test_only:
        best_path = Path(args.checkpoint_dir) / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))

        test_results = trainer.test(test_loader)

        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)

        print(f"\nTest results saved to: {results_path}")
    else:
        trainer.train(num_epochs=args.epochs)

        print("\nLoading best model for testing...")
        best_path = Path(args.checkpoint_dir) / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))

        test_results = trainer.test(test_loader)

        results_path = Path(args.checkpoint_dir) / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)

        print(f"\nTest results saved to: {results_path}")


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    main()
