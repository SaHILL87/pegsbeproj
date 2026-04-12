"""
Training & Testing Script for v15.

Full training pipeline with v15 loss functions.

KEY FIXES:
==========
1. gamma_pos = 2.0 (was 0.0) — forces model to commit on positives
2. ESM2 fine-tuning support (LoRA or last-layer unfreezing)
3. Layer-wise learning rates (ESM2: 1e-5, GNN: 1e-3)
4. Simplified loss mode: --simple-losses drops DPFS/COBC/OWA-ST

Loss schedule (per batch):
    L_total = L_asym_MF + L_asym_BP + L_asym_CC       (base, gamma_pos=2.0)
            + L_hier_MF + L_hier_BP_enhanced + L_hier_CC
            + L_icsel_BP + L_icsel_MF                 (IC-weighted FN penalty)
            + [optional] L_dpfs_BP, L_owa_*, L_cobc, L_homomer_CC, L_chain_head_CC

Usage:
    # Standard training (with fixed gamma_pos):
    python train_v15.py --preproc-dir output_v15/preprocessing

    # Quick diagnostic (simple losses, 20 epochs):
    python train_v15.py --simple-losses --epochs 20

    # ESM2 fine-tuning with LoRA:
    python train_v15.py --esm2-finetune lora --esm2-lr 1e-5

    # ESM2 last-layer unfreezing:
    python train_v15.py --esm2-finetune unfreeze --esm2-unfreeze-layers 2

    # Resume:
    python train_v15.py --resume output_v15/checkpoints

    # Test only:
    python train_v15.py --test-only --checkpoint-dir output_v15/checkpoints

    # Ablation (no chain pool = v11 equivalent):
    python train_v15.py --no-chain-pool
"""

import gc
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*torch-scatter.*")
warnings.filterwarnings("ignore", message=".*pynvml.*")
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*before.*optimizer.step.*")

import numpy as np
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
    _PYNVML_AVAILABLE = False

# ── Reuse existing infrastructure ────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config import TrainingConfig, MemoryConfig
from dataset_v11 import get_dataloaders_v11, ESM2EmbeddingLoader
from go_hierarchy import (
    GOHierarchy, HierarchicalConsistencyLoss, AncestorPropagator, download_obo
)
from train_v9 import (
    build_cooccurrence_embeddings,
    ClassBalancedAsymmetricLoss,
    CooccurrenceRegularizer,
    compute_metrics,
    compute_fmax,
    compute_fmax_perclass,
    MemoryTracker,
    GPUStats,
)

# ── v15 components ─────────────────────────────────────────────
from model_v15 import (
    ProteinGNNv15, create_v15_model,
    count_parameters, count_layer_parameters,
    V15_ESM2_DIM,
)
from losses_v15 import (
    EnhancedHierarchicalLoss,
    DifferentiableFmaxLoss,
    ICSemanticErrorLoss,
    OWASemanticToleranceLoss,
    CrossOntologyCouplingLoss,
    HomomericCCConsistencyLoss,
    ChainHeadBCELoss,
    load_preprocessing_artifacts,
)

# ── ESM2 fine-tuning (optional) ────────────────────────────────
try:
    from esm2_finetune import ESM2LoRA, ESM2FineTunable, ESM2LiveFusion, recover_sequences_batch
    _ESM2_FINETUNE_AVAILABLE = True
except ImportError:
    _ESM2_FINETUNE_AVAILABLE = False
    ESM2LoRA = None
    ESM2FineTunable = None
    ESM2LiveFusion = None
    recover_sequences_batch = None


# ════════════════════════════════════════════════════════════════
#  Trainer V15
# ════════════════════════════════════════════════════════════════

class TrainerV15:
    """
    Full training loop for v15 with all auxiliary losses.

    KEY FIXES:
    - gamma_pos = 2.0 (forces model to commit on positives)
    - ESM2 fine-tuning support with layer-wise LR
    - Simple losses mode (drop DPFS/COBC/OWA-ST)
    """

    def __init__(
        self,
        model: ProteinGNNv15,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        memory_config: MemoryConfig,
        checkpoint_dir: str,
        # Base losses
        asym_loss_mf: ClassBalancedAsymmetricLoss,
        asym_loss_bp: ClassBalancedAsymmetricLoss,
        asym_loss_cc: ClassBalancedAsymmetricLoss,
        # Co-occurrence regularizers (one per ontology)
        cooc_reg_mf: Optional[CooccurrenceRegularizer] = None,
        cooc_reg_bp: Optional[CooccurrenceRegularizer] = None,
        cooc_reg_cc: Optional[CooccurrenceRegularizer] = None,
        # Hierarchy losses (MF and CC use original, BP uses enhanced)
        hier_loss_mf: Optional[HierarchicalConsistencyLoss] = None,
        hier_loss_bp: Optional[EnhancedHierarchicalLoss] = None,
        hier_loss_cc: Optional[HierarchicalConsistencyLoss] = None,
        # Ancestor propagators (eval/test only)
        propagator_mf: Optional[AncestorPropagator] = None,
        propagator_bp: Optional[AncestorPropagator] = None,
        propagator_cc: Optional[AncestorPropagator] = None,
        # v15 auxiliary losses
        dpfs_bp: Optional[DifferentiableFmaxLoss] = None,
        icsel_bp: Optional[ICSemanticErrorLoss] = None,
        icsel_mf: Optional[ICSemanticErrorLoss] = None,
        owa_bp: Optional[OWASemanticToleranceLoss] = None,
        owa_mf: Optional[OWASemanticToleranceLoss] = None,
        cobc: Optional[CrossOntologyCouplingLoss] = None,
        homomer_cc: Optional[HomomericCCConsistencyLoss] = None,
        chain_head_bce: Optional[ChainHeadBCELoss] = None,
        # Training options
        use_amp: bool = True,
        dpfs_warmup_epochs: int = 15,
        dpfs_target_weight: float = 0.10,
        # ESM2 fine-tuning
        esm2_module: Optional[nn.Module] = None,
        esm2_lr: float = 1e-5,
        gnn_lr: float = 1e-3,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.memory_config = memory_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.esm2_module = esm2_module

        # Losses
        self.asym_mf = asym_loss_mf
        self.asym_bp = asym_loss_bp
        self.asym_cc = asym_loss_cc
        self.cooc_reg_mf = cooc_reg_mf
        self.cooc_reg_bp = cooc_reg_bp
        self.cooc_reg_cc = cooc_reg_cc
        self.hier_mf = hier_loss_mf
        self.hier_bp = hier_loss_bp
        self.hier_cc = hier_loss_cc
        self.propagator_mf = propagator_mf
        self.propagator_bp = propagator_bp
        self.propagator_cc = propagator_cc
        self.dpfs_bp = dpfs_bp
        self.icsel_bp = icsel_bp
        self.icsel_mf = icsel_mf
        self.owa_bp = owa_bp
        self.owa_mf = owa_mf
        self.cobc = cobc
        self.homomer_cc = homomer_cc
        self.chain_head_bce = chain_head_bce

        # ESM2 LR (stored for resume path)
        self.esm2_lr = esm2_lr
        self.gnn_lr = gnn_lr

        # DPFS warm-up
        self.dpfs_warmup_epochs = dpfs_warmup_epochs
        self.dpfs_target_weight = dpfs_target_weight

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        if self.esm2_module is not None:
            self.esm2_module = self.esm2_module.to(self.device)

        # Move loss module buffers to device
        for loss_mod in [
            self.asym_mf, self.asym_bp, self.asym_cc,
            self.hier_mf, self.hier_bp, self.hier_cc,
            self.dpfs_bp, self.icsel_bp, self.icsel_mf,
            self.owa_bp, self.owa_mf,
            self.cobc, self.homomer_cc, self.chain_head_bce,
            self.cooc_reg_mf, self.cooc_reg_bp, self.cooc_reg_cc,
        ]:
            if loss_mod is not None and isinstance(loss_mod, nn.Module):
                loss_mod.to(self.device)

        # AMP
        self.use_amp = use_amp and (self.device.type == 'cuda')
        self.scaler = GradScaler('cuda') if self.use_amp else None

        # Optimizer + scheduler with layer-wise LR
        param_groups = []
        if self.esm2_module is not None:
            # Layer-wise LR: ESM2 at lower rate, GNN at higher rate
            esm2_params = list(self.esm2_module.parameters())
            gnn_params = list(self.model.parameters())
            param_groups = [
                {'params': esm2_params, 'lr': esm2_lr, 'name': 'esm2'},
                {'params': gnn_params, 'lr': gnn_lr, 'name': 'gnn'},
            ]
            print(f"[Optimizer] Layer-wise LR: ESM2={esm2_lr:.0e}, GNN={gnn_lr:.0e}")
        else:
            param_groups = [{'params': self.model.parameters(), 'lr': config.learning_rate}]
        
        self.optimizer = AdamW(
            param_groups,
            weight_decay=config.weight_decay,
        )
        total_steps = (
            len(train_loader) // config.gradient_accumulation_steps * config.epochs
        )
        _max_lr = [esm2_lr, gnn_lr] if self.esm2_module is not None else config.learning_rate
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=_max_lr,
            total_steps=max(total_steps, 1),
            pct_start=0.1,
            anneal_strategy='cos',
        )


        # Training state
        self.epoch = 0
        self.best_val_fmax = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.thresholds_mf = None
        self.thresholds_bp = None
        self.thresholds_cc = None
        self._esm_batches = 0
        self._total_batches = 0

        # History
        self.history = defaultdict(list)

        # Monitoring
        self.memory_tracker = MemoryTracker(self.device)
        self.gpu_stats = GPUStats(self.device)

    # ── DPFS warm-up ──────────────────────────────────────────────

    def _update_dpfs_weight(self, epoch: int):
        if self.dpfs_bp is not None:
            ramp = min(1.0, (epoch + 1) / max(self.dpfs_warmup_epochs, 1))
            self.dpfs_bp.weight = self.dpfs_target_weight * ramp

    # ── Model forward helper ───────────────────────────────────────

    def _model_forward(self, batch):
        """Run model forward, returning all 5 outputs."""
        edge_attr = getattr(batch, 'edge_attr', None)
        chain_idx = getattr(batch, 'chain_idx', None)
        esm_emb   = getattr(batch, 'esm_emb', None)

        if esm_emb is not None:
            self._esm_batches += 1
        self._total_batches += 1

        return self.model(
            x=batch.x,
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_attr=edge_attr,
            chain_idx=chain_idx,
            esm_emb=esm_emb,
        )
        # Returns: mf_logits, bp_logits, cc_logits, chain_cc_logits, chain_to_graph

    def _compute_esm2_live(self, batch):
        """Compute ESM2 embeddings from sequences if fine-tuning is enabled."""
        if self.esm2_module is None:
            return  # Use pre-computed embeddings from disk

        # Recover sequences from node features
        sequences = recover_sequences_batch(batch.x, batch.batch)

        # Compute live embeddings with trainable ESM2
        # ESM2 module handles its own training/eval mode
        batch.esm_emb = self.esm2_module(sequences)

    # ── Loss computation ──────────────────────────────────────────

    def _compute_loss(
        self,
        mf_logits, bp_logits, cc_logits,
        chain_cc_logits, chain_to_graph,
        labels_mf, labels_bp, labels_cc,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss. Returns (total, breakdown_dict)."""
        breakdown = {}

        def _add(name, val):
            if isinstance(val, torch.Tensor):
                v = val.float()
                breakdown[name] = v.item()
                return v
            return torch.zeros(1, device=mf_logits.device).squeeze()

        # ── Base asymmetric losses ──
        loss = _add('asym_mf', self.asym_mf(mf_logits, labels_mf))
        loss = loss + _add('asym_bp', self.asym_bp(bp_logits, labels_bp))
        loss = loss + _add('asym_cc', self.asym_cc(cc_logits, labels_cc))

        # ── Co-occurrence regularization ──
        if self.cooc_reg_mf is not None:
            loss = loss + _add('cooc_mf', self.cooc_reg_mf(mf_logits))
        if self.cooc_reg_bp is not None:
            loss = loss + _add('cooc_bp', self.cooc_reg_bp(bp_logits))
        if self.cooc_reg_cc is not None:
            loss = loss + _add('cooc_cc', self.cooc_reg_cc(cc_logits))

        # ── Hierarchy losses ──
        if self.hier_mf is not None:
            loss = loss + _add('hier_mf', self.hier_mf(mf_logits))
        if self.hier_bp is not None:
            loss = loss + _add('hier_bp', self.hier_bp(bp_logits))
        if self.hier_cc is not None:
            loss = loss + _add('hier_cc', self.hier_cc(cc_logits))

        # ── DPFS (BP, with warm-up weight) ──
        if self.dpfs_bp is not None and self.dpfs_bp.weight > 0:
            loss = loss + _add('dpfs_bp', self.dpfs_bp(bp_logits, labels_bp))

        # ── IC-SEL (FN only) ──
        if self.icsel_bp is not None:
            loss = loss + _add('icsel_bp', self.icsel_bp(bp_logits, labels_bp))
        if self.icsel_mf is not None:
            loss = loss + _add('icsel_mf', self.icsel_mf(mf_logits, labels_mf))

        # ── OWA-ST (negatives only) ──
        if self.owa_bp is not None:
            loss = loss + _add('owa_bp', self.owa_bp(bp_logits, labels_bp))
        if self.owa_mf is not None:
            loss = loss + _add('owa_mf', self.owa_mf(mf_logits, labels_mf))

        # ── Cross-ontology coupling ──
        if self.cobc is not None:
            loss = loss + _add('cobc', self.cobc(mf_logits, bp_logits, cc_logits))

        # ── CC-specific losses ──
        if self.homomer_cc is not None and chain_cc_logits.numel() > 0:
            # Need chain_embs for the cosine similarity gate
            # Pass chain_cc_logits as proxy — gate computed from the GATv2 output
            # stored in chain_cc_logits itself (embedding before head)
            # We approximate: use the logit features directly for gate
            # (for true gate, model would need to expose chain_embs — see Note below)
            loss = loss + _add('homomer_cc', self.homomer_cc(
                chain_cc_logits, chain_cc_logits, chain_to_graph
            ))

        if self.chain_head_bce is not None and chain_cc_logits.numel() > 0:
            loss = loss + _add('chain_head_bce', self.chain_head_bce(
                chain_cc_logits, labels_cc, chain_to_graph
            ))

        # ── L2 embedding regularization ──
        emb_reg = self.model.get_embedding_regularization_loss()
        reg_weight = 1e-4
        loss = loss + _add('emb_l2', reg_weight * emb_reg)

        breakdown['total'] = loss.item()
        return loss, breakdown

    # ── Training epoch ────────────────────────────────────────────

    def train_epoch(self) -> float:
        self.model.train()
        if self.esm2_module is not None:
            self.esm2_module.train()
        self._esm_batches = 0
        self._total_batches = 0

        total_loss = 0.0
        n_batches = 0
        accum_steps = self.config.gradient_accumulation_steps

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(
            tqdm(self.train_loader, desc=f"Epoch {self.epoch+1} [train]", leave=False)
        ):
            batch = batch.to(self.device, non_blocking=True)

            # Compute live ESM2 embeddings if fine-tuning
            self._compute_esm2_live(batch)

            with autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                (mf_logits, bp_logits, cc_logits,
                 chain_cc_logits, chain_to_graph) = self._model_forward(batch)

                loss, breakdown = self._compute_loss(
                    mf_logits, bp_logits, cc_logits,
                    chain_cc_logits, chain_to_graph,
                    batch.y_mf, batch.y_bp, batch.y_cc,
                )
                loss = loss / accum_steps

            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * accum_steps
            n_batches += 1

            if (batch_idx + 1) % accum_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            del batch, mf_logits, bp_logits, cc_logits, chain_cc_logits, loss

        return total_loss / max(n_batches, 1)

    # ── Validation ────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> Dict:
        self.model.eval()
        if self.esm2_module is not None:
            self.esm2_module.eval()

        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []
        val_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.val_loader, desc="  [val]", leave=False):
            batch = batch.to(self.device, non_blocking=True)

            # Compute live ESM2 embeddings if fine-tuning
            self._compute_esm2_live(batch)

            with autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                (mf_logits, bp_logits, cc_logits,
                 chain_cc_logits, chain_to_graph) = self._model_forward(batch)

                loss, _ = self._compute_loss(
                    mf_logits, bp_logits, cc_logits,
                    chain_cc_logits, chain_to_graph,
                    batch.y_mf, batch.y_bp, batch.y_cc,
                )

            val_loss += loss.float().item()
            n_batches += 1

            all_mf_preds.append(torch.sigmoid(mf_logits.float()).cpu().numpy())
            all_bp_preds.append(torch.sigmoid(bp_logits.float()).cpu().numpy())
            all_cc_preds.append(torch.sigmoid(cc_logits.float()).cpu().numpy())
            all_mf_labels.append(batch.y_mf.cpu().numpy())
            all_bp_labels.append(batch.y_bp.cpu().numpy())
            all_cc_labels.append(batch.y_cc.cpu().numpy())

            del batch, mf_logits, bp_logits, cc_logits, chain_cc_logits, loss

        mf_preds  = np.concatenate(all_mf_preds)
        bp_preds  = np.concatenate(all_bp_preds)
        cc_preds  = np.concatenate(all_cc_preds)
        mf_labels = np.concatenate(all_mf_labels)
        bp_labels = np.concatenate(all_bp_labels)
        cc_labels = np.concatenate(all_cc_labels)

        # ── Raw metrics ──
        mf_fmax_pc, mf_thr, mf_pr, mf_rc = compute_fmax_perclass(mf_labels, mf_preds)
        bp_fmax_pc, bp_thr, bp_pr, bp_rc = compute_fmax_perclass(bp_labels, bp_preds)
        cc_fmax_pc, cc_thr, cc_pr, cc_rc = compute_fmax_perclass(cc_labels, cc_preds)

        self.thresholds_mf = mf_thr
        self.thresholds_bp = bp_thr
        self.thresholds_cc = cc_thr

        # ── Propagated metrics ──
        mf_prop = self.propagator_mf.propagate(mf_preds) if self.propagator_mf else mf_preds
        bp_prop = self.propagator_bp.propagate(bp_preds) if self.propagator_bp else bp_preds
        cc_prop = self.propagator_cc.propagate(cc_preds) if self.propagator_cc else cc_preds

        mf_fmax_prop, _, mf_pr_prop, mf_rc_prop = compute_fmax_perclass(mf_labels, mf_prop)
        bp_fmax_prop, _, bp_pr_prop, bp_rc_prop = compute_fmax_perclass(bp_labels, bp_prop)
        cc_fmax_prop, _, cc_pr_prop, cc_rc_prop = compute_fmax_perclass(cc_labels, cc_prop)

        combined_raw  = (mf_fmax_pc   + bp_fmax_pc   + cc_fmax_pc)   / 3.0
        combined_prop = (mf_fmax_prop + bp_fmax_prop + cc_fmax_prop) / 3.0
        fmax_best = max(combined_raw, combined_prop)

        return {
            'loss': val_loss / max(n_batches, 1),
            'mf': {'fmax_perclass': mf_fmax_pc, 'fmax_propagated': mf_fmax_prop,
                   'precision_pc': mf_pr, 'recall_pc': mf_rc},
            'bp': {'fmax_perclass': bp_fmax_pc, 'fmax_propagated': bp_fmax_prop,
                   'precision_pc': bp_pr, 'recall_pc': bp_rc},
            'cc': {'fmax_perclass': cc_fmax_pc, 'fmax_propagated': cc_fmax_prop,
                   'precision_pc': cc_pr, 'recall_pc': cc_rc},
            'fmax_perclass': combined_raw,
            'fmax_propagated': combined_prop,
            'fmax_best': fmax_best,
        }

    # ── Checkpoint ────────────────────────────────────────────────

    def save_checkpoint(self, is_best: bool = False):
        ckpt = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'best_val_fmax': self.best_val_fmax,
            'best_epoch': self.best_epoch,
            'history': dict(self.history),
            'model_config': self.model.config,
            'thresholds_mf': self.thresholds_mf.tolist() if self.thresholds_mf is not None else None,
            'thresholds_bp': self.thresholds_bp.tolist() if self.thresholds_bp is not None else None,
            'thresholds_cc': self.thresholds_cc.tolist() if self.thresholds_cc is not None else None,
            'version': 'v15',
        }
        # Save ESM2 fine-tuning state if present
        if self.esm2_module is not None:
            ckpt['esm2_state_dict'] = self.esm2_module.state_dict()
        torch.save(ckpt, self.checkpoint_dir / 'latest.pt')
        if is_best:
            torch.save(ckpt, self.checkpoint_dir / 'best.pt')
            print(f"  → Saved best model (val Fmax: {self.best_val_fmax:.4f})")

        hist_serializable = {}
        for k, v in self.history.items():
            if isinstance(v, list):
                hist_serializable[k] = [
                    float(x) if isinstance(x, (float, np.floating)) else x
                    for x in v
                ]
            else:
                hist_serializable[k] = v
        with open(self.checkpoint_dir / 'history.json', 'w') as f:
            json.dump(hist_serializable, f, indent=2, default=str)

    def load_checkpoint(self, ckpt_path: str, num_epochs: int):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if ckpt.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if self.scaler and ckpt.get('scaler_state_dict'):
            self.scaler.load_state_dict(ckpt['scaler_state_dict'])
        # Load ESM2 fine-tuning state if present
        if self.esm2_module is not None and 'esm2_state_dict' in ckpt:
            self.esm2_module.load_state_dict(ckpt['esm2_state_dict'])
            print("  Loaded ESM2 fine-tuned weights")
        self.epoch = ckpt['epoch'] + 1
        self.best_val_fmax = ckpt.get('best_val_fmax', 0.0)
        self.best_epoch = ckpt.get('best_epoch', 0)
        self.history = defaultdict(list, ckpt.get('history', {}))
        if ckpt.get('thresholds_mf'):
            self.thresholds_mf = np.array(ckpt['thresholds_mf'])
        if ckpt.get('thresholds_bp'):
            self.thresholds_bp = np.array(ckpt['thresholds_bp'])
        if ckpt.get('thresholds_cc'):
            self.thresholds_cc = np.array(ckpt['thresholds_cc'])
        print(f"  Resumed from epoch {self.epoch} | best Fmax={self.best_val_fmax:.4f}")

        # Rebuild scheduler for remaining epochs
        remaining = max(num_epochs - self.epoch, 1)
        steps_per_epoch = len(self.train_loader) // self.config.gradient_accumulation_steps
        esm2_lr = self.esm2_lr if self.esm2_module is not None else self.config.learning_rate
        gnn_lr = self.gnn_lr if self.esm2_module is not None else self.config.learning_rate
        _max_lr = [esm2_lr, gnn_lr] if self.esm2_module is not None else self.config.learning_rate
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=_max_lr,
            total_steps=remaining * steps_per_epoch,
            pct_start=0.05,
            anneal_strategy='cos',
        )

    # ── Main training loop ────────────────────────────────────────

    def train(self, num_epochs: int):
        print(f"\n{'='*70}")
        print("Training v15 (Chain-GATv2 + Multi-head CC Attn + 8 auxiliary losses)")
        print(f"{'='*70}")
        cfg = self.model.config
        print(f"  hidden={cfg['hidden']}, layers={cfg['n_layers']}, "
              f"heads={cfg['heads']}, chain_heads={cfg['chain_heads']}")
        print(f"  ESM2={cfg['esm_dim']}-d, chain_pool={cfg['use_chain_pool']}, "
              f"n_broad_cc={cfg['n_broad_cc']}")
        print(f"  AMP={self.use_amp}, gradient_checkpointing={self.model.use_gradient_checkpointing}")
        print(f"  DPFS warmup: 0 → {self.dpfs_target_weight} over {self.dpfs_warmup_epochs} epochs")
        print(f"  Epochs={num_epochs}, batch={self.config.batch_size}, "
              f"accum={self.config.gradient_accumulation_steps}, "
              f"effective_batch={self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"  Early stopping patience={self.config.early_stopping_patience}")
        print(f"{'='*70}\n")

        start_time = time.time()

        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            # Update DPFS warm-up weight
            self._update_dpfs_weight(epoch)

            self.memory_tracker.reset_peak()

            train_loss = self.train_epoch()

            # Clear caches before validation
            self.train_loader.dataset._cache.clear()
            self.train_loader.dataset._batch_cache.clear()
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

            val_results = self.validate()

            self.val_loader.dataset._cache.clear()
            self.val_loader.dataset._batch_cache.clear()

            val_fmax = val_results['fmax_best']
            is_best  = val_fmax > self.best_val_fmax
            if is_best:
                self.best_val_fmax = val_fmax
                self.best_epoch = epoch + 1
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # History
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_results['loss'])
            self.history['val_fmax_perclass'].append(val_results['fmax_perclass'])
            self.history['val_fmax_propagated'].append(val_results['fmax_propagated'])
            self.history['val_fmax_best'].append(val_fmax)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            esm_cov = self._esm_batches / max(1, self._total_batches)
            self.history['esm2_coverage'].append(esm_cov)
            if self.dpfs_bp is not None:
                self.history['dpfs_weight'].append(self.dpfs_bp.weight)

            # Per-epoch stats
            epoch_time = time.time() - epoch_start
            mf = val_results['mf']
            bp = val_results['bp']
            cc = val_results['cc']

            print(f"\nEpoch {epoch+1}/{num_epochs}  ({epoch_time:.1f}s)")
            print(f"  Train loss: {train_loss:.4f}   Val loss: {val_results['loss']:.4f}")
            print(f"  --- Per-Class Fmax (raw) ---")
            print(f"  MF: {mf['fmax_perclass']:.4f}  BP: {bp['fmax_perclass']:.4f}  "
                  f"CC: {cc['fmax_perclass']:.4f}  Combined: {val_results['fmax_perclass']:.4f}")
            print(f"  --- Per-Class Fmax (propagated) ---")
            print(f"  MF: {mf['fmax_propagated']:.4f}  BP: {bp['fmax_propagated']:.4f}  "
                  f"CC: {cc['fmax_propagated']:.4f}  Combined: {val_results['fmax_propagated']:.4f}")
            print(f"  Best Fmax: {val_fmax:.4f} {'★ (best)' if is_best else ''}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}  "
                  f"Patience: {self.patience_counter}/{self.config.early_stopping_patience}  "
                  f"ESM2 cov: {100*esm_cov:.0f}%")
            if self.dpfs_bp is not None:
                print(f"  DPFS weight: {self.dpfs_bp.weight:.4f}")

            mem = self.memory_tracker.get_stats()
            if mem['peak_gb'] > 0:
                print(f"  VRAM: alloc={mem['allocated_gb']:.2f}GB  "
                      f"reserved={mem['reserved_gb']:.2f}GB  peak={mem['peak_gb']:.2f}GB")

            self.save_checkpoint(is_best=is_best)

            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\n  Early stopping at epoch {epoch+1}")
                break

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"Training complete in {total_time/3600:.1f}h")
        print(f"Best val Fmax: {self.best_val_fmax:.4f} @ epoch {self.best_epoch}")
        print(f"{'='*70}")
        return dict(self.history)

    # ── Test ──────────────────────────────────────────────────────

    @torch.no_grad()
    def test(self, test_loader: DataLoader) -> Dict:
        """Full test evaluation with propagated and per-class threshold Fmax."""
        # Load best checkpoint
        best_ckpt = self.checkpoint_dir / 'best.pt'
        if best_ckpt.exists():
            print(f"\n  Loading best checkpoint: {best_ckpt}")
            ckpt = torch.load(str(best_ckpt), map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'])
            # Load ESM2 fine-tuning state if present
            if self.esm2_module is not None and 'esm2_state_dict' in ckpt:
                self.esm2_module.load_state_dict(ckpt['esm2_state_dict'])
                print("  Loaded ESM2 fine-tuned weights")
        else:
            print("  Warning: no best.pt found; using current model weights")

        self.model.eval()
        if self.esm2_module is not None:
            self.esm2_module.eval()

        all_mf_preds, all_mf_labels = [], []
        all_bp_preds, all_bp_labels = [], []
        all_cc_preds, all_cc_labels = [], []
        esm_batches = total_batches = 0

        for batch in tqdm(test_loader, desc="Testing"):
            batch = batch.to(self.device, non_blocking=True)

            # Compute live ESM2 embeddings if fine-tuning
            self._compute_esm2_live(batch)

            has_esm = getattr(batch, 'esm_emb', None) is not None
            if has_esm:
                esm_batches += 1
            total_batches += 1

            with autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                mf_logits, bp_logits, cc_logits, _, _ = self._model_forward(batch)

            all_mf_preds.append(torch.sigmoid(mf_logits.float()).cpu().numpy())
            all_bp_preds.append(torch.sigmoid(bp_logits.float()).cpu().numpy())
            all_cc_preds.append(torch.sigmoid(cc_logits.float()).cpu().numpy())
            all_mf_labels.append(batch.y_mf.cpu().numpy())
            all_bp_labels.append(batch.y_bp.cpu().numpy())
            all_cc_labels.append(batch.y_cc.cpu().numpy())
            del batch, mf_logits, bp_logits, cc_logits

        mf_preds  = np.concatenate(all_mf_preds)
        bp_preds  = np.concatenate(all_bp_preds)
        cc_preds  = np.concatenate(all_cc_preds)
        mf_labels = np.concatenate(all_mf_labels)
        bp_labels = np.concatenate(all_bp_labels)
        cc_labels = np.concatenate(all_cc_labels)

        # Global threshold Fmax
        mf_fg, _ = compute_fmax(mf_labels, mf_preds)
        bp_fg, _ = compute_fmax(bp_labels, bp_preds)
        cc_fg, _ = compute_fmax(cc_labels, cc_preds)

        mf_metrics = compute_metrics(mf_labels, mf_preds)
        bp_metrics = compute_metrics(bp_labels, bp_preds)
        cc_metrics = compute_metrics(cc_labels, cc_preds)
        mf_metrics['fmax_global'] = mf_fg
        bp_metrics['fmax_global'] = bp_fg
        cc_metrics['fmax_global'] = cc_fg

        # Per-class threshold Fmax (raw)
        mf_fpc, mf_thr, mf_pr, mf_rc = compute_fmax_perclass(mf_labels, mf_preds)
        bp_fpc, bp_thr, bp_pr, bp_rc = compute_fmax_perclass(bp_labels, bp_preds)
        cc_fpc, cc_thr, cc_pr, cc_rc = compute_fmax_perclass(cc_labels, cc_preds)

        mf_metrics.update({'fmax_perclass': mf_fpc, 'precision_pc': mf_pr, 'recall_pc': mf_rc})
        bp_metrics.update({'fmax_perclass': bp_fpc, 'precision_pc': bp_pr, 'recall_pc': bp_rc})
        cc_metrics.update({'fmax_perclass': cc_fpc, 'precision_pc': cc_pr, 'recall_pc': cc_rc})

        # Propagated Fmax
        mf_prop = self.propagator_mf.propagate(mf_preds) if self.propagator_mf else mf_preds
        bp_prop = self.propagator_bp.propagate(bp_preds) if self.propagator_bp else bp_preds
        cc_prop = self.propagator_cc.propagate(cc_preds) if self.propagator_cc else cc_preds

        mf_fp, _, mf_pp, mf_rp = compute_fmax_perclass(mf_labels, mf_prop)
        bp_fp, _, bp_pp, bp_rp = compute_fmax_perclass(bp_labels, bp_prop)
        cc_fp, _, cc_pp, cc_rp = compute_fmax_perclass(cc_labels, cc_prop)

        mf_metrics.update({'fmax_propagated': mf_fp, 'precision_prop': mf_pp, 'recall_prop': mf_rp})
        bp_metrics.update({'fmax_propagated': bp_fp, 'precision_prop': bp_pp, 'recall_prop': bp_rp})
        cc_metrics.update({'fmax_propagated': cc_fp, 'precision_prop': cc_pp, 'recall_prop': cc_rp})

        comb_global  = (mf_fg  + bp_fg  + cc_fg)  / 3.0
        comb_raw     = (mf_fpc + bp_fpc + cc_fpc)  / 3.0
        comb_prop    = (mf_fp  + bp_fp  + cc_fp)   / 3.0
        comb_best    = max(comb_raw, comb_prop)
        esm_cov      = esm_batches / max(1, total_batches)

        results = {
            'mf': mf_metrics, 'bp': bp_metrics, 'cc': cc_metrics,
            'combined_fmax_global':   comb_global,
            'combined_fmax_perclass': comb_raw,
            'combined_fmax_propagated': comb_prop,
            'combined_fmax_best':     comb_best,
            'best_epoch': self.best_epoch,
            'esm2_test_coverage': esm_cov,
            'model_version': 'v15',
        }

        # ── Print results ──
        print(f"\n{'='*70}")
        print("TEST RESULTS (v15 - Chain-GATv2 + Multi-head CC + 8 aux losses)")
        print(f"{'='*70}")
        print(f"Architecture: {self.model.config}")
        print(f"ESM2 test coverage: {100*esm_cov:.1f}%\n")
        print(f"--- Global Threshold Fmax ---")
        print(f"MF: {mf_fg:.4f}  AUPRC: {mf_metrics.get('micro_auprc',0):.4f}")
        print(f"BP: {bp_fg:.4f}  AUPRC: {bp_metrics.get('micro_auprc',0):.4f}")
        print(f"CC: {cc_fg:.4f}  AUPRC: {cc_metrics.get('micro_auprc',0):.4f}")
        print(f"Combined: {comb_global:.4f}\n")
        print(f"--- Per-Class Threshold Fmax (raw) ---")
        print(f"MF: {mf_fpc:.4f}  P: {mf_pr:.4f}  R: {mf_rc:.4f}")
        print(f"BP: {bp_fpc:.4f}  P: {bp_pr:.4f}  R: {bp_rc:.4f}")
        print(f"CC: {cc_fpc:.4f}  P: {cc_pr:.4f}  R: {cc_rc:.4f}")
        print(f"Combined: {comb_raw:.4f}\n")
        print(f"--- Per-Class Threshold Fmax (propagated) ---")
        print(f"MF: {mf_fp:.4f}  P: {mf_pp:.4f}  R: {mf_rp:.4f}")
        print(f"BP: {bp_fp:.4f}  P: {bp_pp:.4f}  R: {bp_rp:.4f}")
        print(f"CC: {cc_fp:.4f}  P: {cc_pp:.4f}  R: {cc_rp:.4f}")
        print(f"Combined: {comb_prop:.4f} (Δ{comb_prop - comb_raw:+.4f})\n")
        print(f"Best Combined Fmax: {comb_best:.4f}")
        print(f"{'='*70}")

        results_path = self.checkpoint_dir / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Results saved → {results_path}")

        return results


# ════════════════════════════════════════════════════════════════
#  Build all losses from preprocessing artifacts
# ════════════════════════════════════════════════════════════════

def build_v15_losses(
    artifacts: Dict,
    go_hierarchy: GOHierarchy,
    mf_terms: List[str],
    bp_terms: List[str],
    cc_terms: List[str],
    annotations_mf: Dict,
    annotations_bp: Dict,
    annotations_cc: Dict,
    hier_weight_mf_cc: float = 0.05,
    hier_weight_bp: float = 0.10,
    hier_margin_bp: float = 0.03,
    dpfs_target_weight: float = 0.10,
    icsel_weight: float = 0.10,
    owa_weight_bp: float = 0.10,
    owa_weight_mf: float = 0.08,
    cobc_weight: float = 0.02,
    homomer_weight: float = 0.05,
    chain_bce_weight: float = 0.10,
    use_cooc_reg: bool = True,
):
    """Build and return all loss objects for v15."""

    losses = {}

    # ── Compute class counts from annotations ──
    def compute_class_counts(annotations: Dict, terms: List[str]) -> np.ndarray:
        term_to_idx = {t: i for i, t in enumerate(terms)}
        counts = np.zeros(len(terms), dtype=np.float64)
        for pdb, term_list in annotations.items():
            for term in term_list:
                if term in term_to_idx:
                    counts[term_to_idx[term]] += 1
        return counts + 1  # Add 1 to avoid zero counts

    class_counts_mf = compute_class_counts(annotations_mf, mf_terms)
    class_counts_bp = compute_class_counts(annotations_bp, bp_terms)
    class_counts_cc = compute_class_counts(annotations_cc, cc_terms)

    # ── Asymmetric losses (reuse v9 builder) ──
    asym_mf = ClassBalancedAsymmetricLoss(class_counts_mf)
    asym_bp = ClassBalancedAsymmetricLoss(class_counts_bp)
    asym_cc = ClassBalancedAsymmetricLoss(class_counts_cc)
    losses['asym'] = (asym_mf, asym_bp, asym_cc)

    # ── Co-occurrence regularizers (one per ontology) ──
    cooc_reg_mf = cooc_reg_bp = cooc_reg_cc = None
    if use_cooc_reg:
        cooc_reg_mf = CooccurrenceRegularizer(annotations_mf, mf_terms)
        cooc_reg_bp = CooccurrenceRegularizer(annotations_bp, bp_terms)
        cooc_reg_cc = CooccurrenceRegularizer(annotations_cc, cc_terms)
    losses['cooc_reg'] = (cooc_reg_mf, cooc_reg_bp, cooc_reg_cc)

    # ── Hierarchy losses ──
    mf_c, mf_p = go_hierarchy.get_edges(mf_terms)
    bp_c, bp_p = go_hierarchy.get_edges(bp_terms)
    cc_c, cc_p = go_hierarchy.get_edges(cc_terms)

    hier_mf = HierarchicalConsistencyLoss(mf_c, mf_p, weight=hier_weight_mf_cc, margin=0.0)
    hier_bp = EnhancedHierarchicalLoss(bp_c, bp_p, weight=hier_weight_bp, margin=hier_margin_bp)
    hier_cc = HierarchicalConsistencyLoss(cc_c, cc_p, weight=hier_weight_mf_cc, margin=0.0)
    losses['hier'] = (hier_mf, hier_bp, hier_cc)

    # ── Ancestor propagators ──
    mf_anc = go_hierarchy.get_ancestor_matrix(mf_terms)
    bp_anc = go_hierarchy.get_ancestor_matrix(bp_terms)
    cc_anc = go_hierarchy.get_ancestor_matrix(cc_terms)
    prop_mf = AncestorPropagator(mf_anc)
    prop_bp = AncestorPropagator(bp_anc)
    prop_cc = AncestorPropagator(cc_anc)
    losses['propagators'] = (prop_mf, prop_bp, prop_cc)

    # ── DPFS (BP only, weight managed by warm-up) ──
    dpfs_bp = DifferentiableFmaxLoss(weight=0.0, min_positives=1)  # starts at 0
    losses['dpfs_bp'] = dpfs_bp

    # ── IC-SEL (FN only, BP+MF) ──
    icsel_bp = icsel_mf = None
    if artifacts.get('ic_bp') is not None:
        icsel_bp = ICSemanticErrorLoss(artifacts['ic_bp'], weight=icsel_weight)
    if artifacts.get('ic_mf') is not None:
        icsel_mf = ICSemanticErrorLoss(artifacts['ic_mf'], weight=icsel_weight)
    losses['icsel'] = (icsel_bp, icsel_mf)

    # ── OWA-ST (negatives, BP+MF) ──
    owa_bp = owa_mf = None
    if artifacts.get('lin_sim_bp') is not None:
        owa_bp = OWASemanticToleranceLoss(artifacts['lin_sim_bp'], weight=owa_weight_bp)
    if artifacts.get('lin_sim_mf') is not None:
        owa_mf = OWASemanticToleranceLoss(artifacts['lin_sim_mf'], weight=owa_weight_mf)
    losses['owa'] = (owa_bp, owa_mf)

    # ── COBC ──
    cobc = None
    if artifacts.get('cobc_rules') is not None:
        rules = artifacts['cobc_rules']
        mf_cc_rules = [tuple(r) for r in rules.get('mf_cc', [])]
        mf_bp_rules = [tuple(r) for r in rules.get('mf_bp', [])]
        if mf_cc_rules or mf_bp_rules:
            cobc = CrossOntologyCouplingLoss(mf_cc_rules, mf_bp_rules, weight=cobc_weight)
    losses['cobc'] = cobc

    # ── Homomeric CC consistency ──
    homomer_cc = HomomericCCConsistencyLoss(weight=homomer_weight)
    losses['homomer_cc'] = homomer_cc

    # ── Chain head BCE ──
    chain_head_bce = None
    if artifacts.get('broad_cc_map') is not None:
        chain_head_bce = ChainHeadBCELoss(artifacts['broad_cc_map'], weight=chain_bce_weight)
    losses['chain_head_bce'] = chain_head_bce

    return losses


# ════════════════════════════════════════════════════════════════
#  Main entry point
# ════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(description='v15 Training')
    # Paths
    parser.add_argument('--graphs-dir',    type=str, default='output_v10/graphs_v10')
    parser.add_argument('--esm2-dir',      type=str, default='output_v11/esm2_embeddings')
    parser.add_argument('--esm2-dim',      type=int, default=V15_ESM2_DIM)
    parser.add_argument('--obo-file',      type=str, default='go-basic.obo')
    parser.add_argument('--annotation-file', type=str,
                        default='nrPDB-GO_2019.06.18_annot.tsv')
    parser.add_argument('--preproc-dir',   type=str, default='output_v15/preprocessing',
                        help='Directory from preprocess_v15.py output')
    parser.add_argument('--checkpoint-dir', type=str, default='output_v15/checkpoints')
    parser.add_argument('--resume',        type=str, default=None)
    # Training hyperparameters
    parser.add_argument('--epochs',        type=int,   default=100)
    parser.add_argument('--batch-size',    type=int,   default=12)
    parser.add_argument('--accum-steps',   type=int,   default=1)
    parser.add_argument('--lr',            type=float, default=4e-4)
    parser.add_argument('--weight-decay',  type=float, default=0.01)
    parser.add_argument('--vram-gb',       type=float, default=8.0)
    parser.add_argument('--num-workers',   type=int,   default=2)
    parser.add_argument('--patience',      type=int,   default=20)
    # Loss weights
    parser.add_argument('--hier-weight-mf-cc', type=float, default=0.05)
    parser.add_argument('--hier-weight-bp',    type=float, default=0.10)
    parser.add_argument('--hier-margin-bp',    type=float, default=0.03)
    parser.add_argument('--dpfs-weight',       type=float, default=0.10)
    parser.add_argument('--dpfs-warmup',       type=int,   default=15)
    parser.add_argument('--icsel-weight',      type=float, default=0.10)
    parser.add_argument('--owa-weight-bp',     type=float, default=0.10)
    parser.add_argument('--owa-weight-mf',     type=float, default=0.08)
    parser.add_argument('--cobc-weight',       type=float, default=0.02)
    parser.add_argument('--homomer-weight',    type=float, default=0.05)
    parser.add_argument('--chain-bce-weight',  type=float, default=0.10)
    # Toggles
    parser.add_argument('--no-chain-pool',   action='store_true')
    parser.add_argument('--no-label-embed',  action='store_true')
    parser.add_argument('--no-cooc-reg',     action='store_true')
    parser.add_argument('--no-propagation',  action='store_true')
    parser.add_argument('--no-amp',          action='store_true')
    parser.add_argument('--test-only',       action='store_true')
    # ESM2 fine-tuning
    parser.add_argument('--esm2-finetune',   type=str, choices=['lora', 'unfreeze', 'none'],
                        default='none', help='ESM2 fine-tuning mode')
    parser.add_argument('--esm2-rank',       type=int, default=8, help='LoRA rank')
    parser.add_argument('--esm2-unfreeze-layers', type=int, default=2)
    parser.add_argument('--esm2-lr',         type=float, default=1e-5,
                        help='Learning rate for ESM2 (much lower than GNN)')
    parser.add_argument('--gnn-lr',          type=float, default=1e-3,
                        help='Learning rate for GNN layers')
    # Simplified loss mode
    parser.add_argument('--simple-losses',   action='store_true',
                        help='Use simplified losses (drop DPFS/COBC/OWA-ST)')
    args = parser.parse_args()

    # ── Load GO hierarchy ──
    print("\n" + "="*60)
    print("Loading GO Hierarchy")
    print("="*60)
    if not Path(args.obo_file).exists():
        download_obo(args.obo_file)
    go_hier = GOHierarchy(args.obo_file)

    # ── Load preprocessing artifacts ──
    print("\n" + "="*60)
    print(f"Loading v15 preprocessing artifacts from: {args.preproc_dir}")
    print("="*60)
    artifacts = load_preprocessing_artifacts(args.preproc_dir)

    # ── Data loaders ──
    print("\n" + "="*60)
    print("Creating data loaders")
    print("="*60)
    eval_bs = max(args.batch_size // 2, 1)
    train_loader, val_loader, test_loader, train_dataset, esm2_loader = get_dataloaders_v11(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        esm2_dir=args.esm2_dir,
        esm2_dim=args.esm2_dim,
        batch_size=args.batch_size,
        eval_batch_size=eval_bs,
        num_workers=args.num_workers,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
    )
    mf_terms = train_dataset.parser.mf_terms
    bp_terms = train_dataset.parser.bp_terms
    cc_terms = train_dataset.parser.cc_terms
    esm_dim  = esm2_loader.esm_dim if esm2_loader else args.esm2_dim
    n_broad_cc = int(len(artifacts['broad_cc_indices'])) if artifacts.get('broad_cc_indices') is not None else 30

    print(f"  Train: {len(train_loader.dataset)}  Val: {len(val_loader.dataset)}  "
          f"Test: {len(test_loader.dataset)}")
    print(f"  MF:{len(mf_terms)}  BP:{len(bp_terms)}  CC:{len(cc_terms)}  n_broad_cc:{n_broad_cc}")

    # ── Verify GO vocabulary matches preprocessing ──
    if artifacts.get('vocabulary') is not None:
        saved_vocab = artifacts['vocabulary']
        assert len(saved_vocab['mf']) == len(mf_terms), "MF vocabulary mismatch between dataset and preprocessing"
        assert len(saved_vocab['bp']) == len(bp_terms), "BP vocabulary mismatch"
        assert len(saved_vocab['cc']) == len(cc_terms), "CC vocabulary mismatch"
        print("  Vocabulary match: OK")

    # ── Build losses ──
    print("\n" + "="*60)
    print("Building Loss Functions")
    print("="*60)
    annotations = train_dataset.parser.annotations
    ann_mf = {p: a.get('mf', []) for p, a in annotations.items()}
    ann_bp = {p: a.get('bp', []) for p, a in annotations.items()}
    ann_cc = {p: a.get('cc', []) for p, a in annotations.items()}

    # Simple losses mode: disable DPFS, COBC, OWA-ST
    if args.simple_losses:
        print("  [--simple-losses] Disabling DPFS, COBC, OWA-ST")
        args.dpfs_weight = 0.0
        args.cobc_weight = 0.0
        args.owa_weight_bp = 0.0
        args.owa_weight_mf = 0.0
        args.homomer_weight = 0.0
        args.chain_bce_weight = 0.0

    all_losses = build_v15_losses(
        artifacts=artifacts,
        go_hierarchy=go_hier,
        mf_terms=mf_terms, bp_terms=bp_terms, cc_terms=cc_terms,
        annotations_mf=ann_mf, annotations_bp=ann_bp, annotations_cc=ann_cc,
        hier_weight_mf_cc=args.hier_weight_mf_cc,
        hier_weight_bp=args.hier_weight_bp,
        hier_margin_bp=args.hier_margin_bp,
        dpfs_target_weight=args.dpfs_weight,
        icsel_weight=args.icsel_weight,
        owa_weight_bp=args.owa_weight_bp,
        owa_weight_mf=args.owa_weight_mf,
        cobc_weight=args.cobc_weight,
        homomer_weight=args.homomer_weight,
        chain_bce_weight=args.chain_bce_weight,
        use_cooc_reg=not args.no_cooc_reg,
    )

    # ── Determine label embedding dimension based on VRAM ──
    if args.vram_gb >= 8.0:
        label_emb_dim = 256
    elif args.vram_gb >= 6.0:
        label_emb_dim = 192
    else:
        label_emb_dim = 128

    # ── Co-occurrence embeddings for label init ──
    init_emb_mf = init_emb_bp = init_emb_cc = None
    if not args.no_label_embed:
        try:
            init_emb_mf = build_cooccurrence_embeddings(ann_mf, mf_terms, emb_dim=label_emb_dim)
            init_emb_bp = build_cooccurrence_embeddings(ann_bp, bp_terms, emb_dim=label_emb_dim)
            init_emb_cc = build_cooccurrence_embeddings(ann_cc, cc_terms, emb_dim=label_emb_dim)
        except Exception as e:
            print(f"  Warning: co-occurrence embedding init failed ({e}), using random init")

    # ── Create model ──
    print("\n" + "="*60)
    print("Creating v15 model")
    print("="*60)
    model = create_v15_model(
        n_mf=len(mf_terms), n_bp=len(bp_terms), n_cc=len(cc_terms),
        n_broad_cc=n_broad_cc,
        vram_gb=args.vram_gb,
        esm_dim=esm_dim,
        use_label_embed=not args.no_label_embed,
        use_chain_pool=not args.no_chain_pool,
        init_embeddings_mf=init_emb_mf,
        init_embeddings_bp=init_emb_bp,
        init_embeddings_cc=init_emb_cc,
    )
    total_params = count_parameters(model)
    print(f"\nv15 model — total parameters: {total_params:,}")
    for name, cnt in count_layer_parameters(model).items():
        print(f"  {name:30s}: {cnt:>8,}  ({100*cnt/total_params:.1f}%)")

    # ── Create trainer ──
    hier_mf, hier_bp, hier_cc = all_losses['hier']
    prop_mf, prop_bp, prop_cc = all_losses['propagators']
    icsel_bp, icsel_mf        = all_losses['icsel']
    owa_bp, owa_mf            = all_losses['owa']

    training_cfg = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        gradient_accumulation_steps=args.accum_steps,
    )
    memory_cfg = MemoryConfig(max_batch_memory_mb=3000.0, clear_cache_every=50)

    asym_mf, asym_bp, asym_cc = all_losses['asym']

    # ── ESM2 fine-tuning setup ──
    esm2_module = None
    if args.esm2_finetune != 'none':
        if not _ESM2_FINETUNE_AVAILABLE:
            print("[ERROR] ESM2 fine-tuning requested but esm2_finetune.py not found")
            print("  Run without --esm2-finetune or ensure esm2_finetune.py is in the same directory")
            sys.exit(1)
        
        print(f"\n[ESM2 Fine-tuning] Mode: {args.esm2_finetune}")
        if args.esm2_finetune == 'lora':
            esm2_module = ESM2LoRA(
                model_name='esm2_t33_650M_UR50D',
                rank=args.esm2_rank
            )
            print(f"  LoRA rank={args.esm2_rank}, trainable params: ~0.5M")
        else:  # unfreeze
            esm2_module = ESM2FineTunable(
                model_name='esm2_t33_650M_UR50D',
                unfreeze_last_n=args.esm2_unfreeze_layers
            )
            print(f"  Unfreezing last {args.esm2_unfreeze_layers} layers")
        print(f"  ESM2 LR: {args.esm2_lr:.0e}, GNN LR: {args.gnn_lr:.0e}")

    trainer = TrainerV15(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_cfg,
        memory_config=memory_cfg,
        checkpoint_dir=args.checkpoint_dir if not args.resume else args.resume,
        asym_loss_mf=asym_mf,
        asym_loss_bp=asym_bp,
        asym_loss_cc=asym_cc,
        cooc_reg_mf=all_losses['cooc_reg'][0],
        cooc_reg_bp=all_losses['cooc_reg'][1],
        cooc_reg_cc=all_losses['cooc_reg'][2],
        hier_loss_mf=hier_mf,
        hier_loss_bp=hier_bp,
        hier_loss_cc=hier_cc,
        propagator_mf=None if args.no_propagation else prop_mf,
        propagator_bp=None if args.no_propagation else prop_bp,
        propagator_cc=None if args.no_propagation else prop_cc,
        dpfs_bp=all_losses['dpfs_bp'] if not args.simple_losses else None,
        icsel_bp=icsel_bp,
        icsel_mf=icsel_mf,
        owa_bp=owa_bp if not args.simple_losses else None,
        owa_mf=owa_mf if not args.simple_losses else None,
        cobc=all_losses['cobc'] if not args.simple_losses else None,
        homomer_cc=all_losses['homomer_cc'] if not args.simple_losses else None,
        chain_head_bce=all_losses['chain_head_bce'] if not args.simple_losses else None,
        use_amp=not args.no_amp,
        dpfs_warmup_epochs=args.dpfs_warmup,
        dpfs_target_weight=args.dpfs_weight,
        esm2_module=esm2_module,
        esm2_lr=args.esm2_lr,
        gnn_lr=args.gnn_lr,
    )

    # ── Resume ──
    if args.resume:
        latest = Path(args.resume) / 'latest.pt'
        if latest.exists():
            trainer.load_checkpoint(str(latest), num_epochs=args.epochs)

    # ── Test-only mode ──
    if args.test_only:
        trainer.test(test_loader)
        return

    # ── Train ──
    trainer.train(num_epochs=args.epochs)

    # ── Final test ──
    print("\n" + "="*60)
    print("Running final test evaluation")
    print("="*60)
    trainer.test(test_loader)


if __name__ == '__main__':
    main()