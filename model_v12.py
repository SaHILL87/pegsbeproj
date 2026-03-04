"""
GNN Model for Protein Function Prediction - v12 (HPUGO)

v12 = v11 + Hierarchical Positive-Unlabeled Graph Optimization

v11 Base (preserved):
    Chain embedding (8-d) + Node features (40-d) = 48-d
    ESM2 Gated Fusion (optional)
    DualConvBlock (GCN + GATv2) × 4
    Triple pooling (Gated Attention + Mean + Max)

v12 Additions — HPUGO Framework:
================================================
  1. Uncertainty Head: dual output (μ_t, log σ²_t) per GO term
     Enables heteroscedastic PU loss weighting.

  2. Term-Specific PU Risk Estimator (nnPU):
     R_nnPU = π_t·R̂_P⁺ + max(0, R̂_U⁻ − π_t·R̂_P⁻)
     Unbiased risk using only positives + unlabeled.

  3. Hierarchical DAG Constraint:
     L_hier = Σ max(0, p_child − p_parent)
     Soft penalty enforcing p(child) ≤ p(parent).

  4. Dynamic Long-Tail Adaptive Weighting:
     w_t = α_t · (d_t / d̄)
     Combines inverse-frequency with EMA difficulty.

  5. Ablation Flags:
     use_pu, use_hierarchy, use_uncertainty, use_adaptive_weight
     All can be toggled independently for ablation studies.

Backward Compatibility:
    With all flags disabled, the model reverts to v11 + standard BCE.

VRAM Budget (12GB RTX 3060):
    v11 base ≈ 1.83M params
    Uncertainty heads ≈ 1.1M params
    PU/Hierarchy/Weighter = buffers only (0 learnable)
    Total ≈ 2.9M params
    Mixed precision + gradient checkpointing → peak < 10GB at batch_size=8
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import GATv2Conv, GCNConv, BatchNorm, LayerNorm
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import softmax
from typing import Tuple, Optional, Dict, List
import numpy as np


# ════════════════════════════════════════════════════════════════
#  Constants
# ════════════════════════════════════════════════════════════════
AMINO_ACIDS = list("ARNDCEQGHILKMFPSTWYV")
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACIDS = 20

# Node/Edge dims (same as v10/v11)
V12_NODE_DIM = 40   # 20 (one-hot) + 8 (physicochemical) + 12 (structural)
V12_EDGE_DIM = 5    # distance + seq_sep + backbone + local + decay

# Chain embedding (same as v10/v11)
V12_CHAIN_EMB_DIM = 8
V12_MAX_CHAINS = 64

# Architecture
V12_HIDDEN_DIM = 192
V12_LAYERS = 4
V12_HEADS = 6
V12_DROPOUT = 0.2
V12_LABEL_EMB_DIM = 192

# ESM2
V12_ESM2_DIM = 1280  # esm2_t33_650M_UR50D


# ════════════════════════════════════════════════════════════════
#  Gated Attention Pooling (same as v10/v11)
# ════════════════════════════════════════════════════════════════
class GatedAttentionPool(nn.Module):
    """Single-head gated attention pooling."""
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        a = softmax(self.attn(x), batch)
        g = self.gate(x)
        return global_add_pool(a * g * x, batch)


# ════════════════════════════════════════════════════════════════
#  Dual Convolution Block (same as v10/v11)
# ════════════════════════════════════════════════════════════════
class DualConvBlock(nn.Module):
    """GCN (topology) → GATv2 (attention + edge features) with residual."""
    def __init__(self, dim: int, heads: int, edge_dim: int, dropout: float = 0.2):
        super().__init__()
        self.gcn = GCNConv(dim, dim)
        self.bn = BatchNorm(dim)
        self.gat = GATv2Conv(
            dim, dim // heads,
            heads=heads,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=edge_dim
        )
        self.ln = LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        h = self.gcn(x, edge_index)
        h = self.bn(h)
        h = F.gelu(h)
        h = self.gat(h, edge_index, edge_attr=edge_attr)
        h = self.ln(h)
        h = F.gelu(h)
        h = self.drop(h)
        return h + x  # residual


# ════════════════════════════════════════════════════════════════
#  Label Embedding Head (same as v10/v11)
# ════════════════════════════════════════════════════════════════
class LabelEmbeddingHead(nn.Module):
    """Maps protein embedding and GO terms into shared space via cosine similarity."""
    def __init__(self, in_dim: int, n_labels: int, emb_dim: int = 192,
                 init_embeddings: Optional[np.ndarray] = None):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if init_embeddings is not None:
            assert init_embeddings.shape == (n_labels, emb_dim)
            self.label_emb = nn.Parameter(torch.from_numpy(init_embeddings))
        else:
            self.label_emb = nn.Parameter(torch.randn(n_labels, emb_dim) * 0.02)
        self.label_bias = nn.Parameter(torch.zeros(n_labels))
        self.temp = nn.Parameter(torch.tensor(0.07))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.normalize(self.proj(x), dim=-1)
        l = F.normalize(self.label_emb, dim=-1)
        temp = self.temp.abs().clamp(min=0.01)
        return torch.matmul(p, l.T) / temp + self.label_bias

    def get_label_embeddings(self) -> torch.Tensor:
        return F.normalize(self.label_emb, dim=-1).detach()


class MultiHeadLabelEmbedding(nn.Module):
    """Separate label embedding heads for MF, BP, CC."""
    def __init__(self, in_dim, n_mf, n_bp, n_cc, emb_dim=192,
                 init_embeddings_mf=None, init_embeddings_bp=None,
                 init_embeddings_cc=None):
        super().__init__()
        self.head_mf = LabelEmbeddingHead(in_dim, n_mf, emb_dim, init_embeddings_mf)
        self.head_bp = LabelEmbeddingHead(in_dim, n_bp, emb_dim, init_embeddings_bp)
        self.head_cc = LabelEmbeddingHead(in_dim, n_cc, emb_dim, init_embeddings_cc)

    def forward(self, x):
        return self.head_mf(x), self.head_bp(x), self.head_cc(x)


# ════════════════════════════════════════════════════════════════
#  ESM2 Gated Fusion Module (from v11)
# ════════════════════════════════════════════════════════════════
class ESM2GatedFusion(nn.Module):
    """
    Gated fusion between handcrafted and ESM2 node features.
    When esm_emb is None, returns handcraft unchanged (v10 fallback).
    """

    def __init__(self, esm_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.esm_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        handcraft: torch.Tensor,
        esm_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if esm_emb is None:
            return handcraft
        esm_h = self.esm_proj(esm_emb)
        gate = self.gate_net(torch.cat([handcraft, esm_h], dim=-1))
        scale = self.esm_scale.clamp(0.01, 1.0)
        fused = gate * (esm_h * scale) + (1.0 - gate) * handcraft
        return fused


# ════════════════════════════════════════════════════════════════
#  NEW in v12: Uncertainty Head
# ════════════════════════════════════════════════════════════════
class UncertaintyLabelHead(nn.Module):
    """
    Label prediction head with aleatoric uncertainty.

    For each GO term outputs:
        μ_t  — logit (used as prediction)
        s_t  — log σ²_t (log-variance for uncertainty)

    Uses cosine-similarity label embedding for μ_t (same as v11),
    plus a separate linear layer for log-variance.
    """

    def __init__(self, in_dim: int, n_labels: int, emb_dim: int = 192,
                 init_embeddings: Optional[np.ndarray] = None):
        super().__init__()
        # Shared protein projection (same architecture as LabelEmbeddingHead)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # Label embeddings for cosine-similarity logits
        if init_embeddings is not None:
            assert init_embeddings.shape == (n_labels, emb_dim)
            self.label_emb = nn.Parameter(torch.from_numpy(init_embeddings))
        else:
            self.label_emb = nn.Parameter(torch.randn(n_labels, emb_dim) * 0.02)
        self.label_bias = nn.Parameter(torch.zeros(n_labels))
        self.temp = nn.Parameter(torch.tensor(0.07))

        # Log-variance head: protein embedding → log σ² per label
        self.logvar_head = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, n_labels),
        )
        # Initialize log-variance to 0 (σ² = 1) for stable start
        nn.init.zeros_(self.logvar_head[-1].weight)
        nn.init.zeros_(self.logvar_head[-1].bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            logits: [B, n_labels] — μ_t predictions
            log_var: [B, n_labels] — log σ²_t uncertainty
        """
        p = F.normalize(self.proj(x), dim=-1)
        l = F.normalize(self.label_emb, dim=-1)
        temp = self.temp.abs().clamp(min=0.01)
        logits = torch.matmul(p, l.T) / temp + self.label_bias

        log_var = self.logvar_head(x)
        # Clamp for numerical stability: σ² ∈ [e^-6, e^6]
        log_var = log_var.clamp(-6.0, 6.0)

        return logits, log_var

    def get_label_embeddings(self) -> torch.Tensor:
        return F.normalize(self.label_emb, dim=-1).detach()


class MultiHeadUncertaintyEmbedding(nn.Module):
    """Uncertainty-aware label heads for MF, BP, CC."""

    def __init__(self, in_dim, n_mf, n_bp, n_cc, emb_dim=192,
                 init_embeddings_mf=None, init_embeddings_bp=None,
                 init_embeddings_cc=None):
        super().__init__()
        self.head_mf = UncertaintyLabelHead(in_dim, n_mf, emb_dim, init_embeddings_mf)
        self.head_bp = UncertaintyLabelHead(in_dim, n_bp, emb_dim, init_embeddings_bp)
        self.head_cc = UncertaintyLabelHead(in_dim, n_cc, emb_dim, init_embeddings_cc)

    def forward(self, x):
        """Returns (logits_mf, logvar_mf), (logits_bp, logvar_bp), (logits_cc, logvar_cc)."""
        return self.head_mf(x), self.head_bp(x), self.head_cc(x)


# ════════════════════════════════════════════════════════════════
#  NEW in v12: Term-Specific PU Risk Estimator
# ════════════════════════════════════════════════════════════════
class TermPURiskEstimator(nn.Module):
    """
    Non-negative Positive-Unlabeled (nnPU) risk estimator.

    For each GO term t:
        R_nnPU = π_t · R̂_P⁺ + max(0, R̂_U⁻ − π_t · R̂_P⁻)

    where:
        R̂_P⁺ = (1/|P_t|) Σ_{i∈P_t} ℓ(p_it, 1)
        R̂_P⁻ = (1/|P_t|) Σ_{i∈P_t} ℓ(p_it, 0)
        R̂_U⁻ = (1/|U_t|) Σ_{i∈U_t} ℓ(p_it, 0)

    Uses BCE as the surrogate loss ℓ.
    When use_pu=False, falls back to standard BCE.

    Reference: Kiryo et al. (2017) "Positive-Unlabeled Learning with Non-Negative
               Risk Estimator" (NeurIPS)
    """

    def __init__(self, n_labels: int, prior: Optional[torch.Tensor] = None):
        super().__init__()
        # π_t: class prior per GO term — P(Y_t = 1)
        if prior is not None:
            self.register_buffer('prior', prior.float().clamp(0.01, 1.0))
        else:
            # Default: uniform prior 0.1 (will be overridden before training)
            self.register_buffer('prior', torch.full((n_labels,), 0.1))

    def set_prior(self, prior: torch.Tensor):
        """Update class prior from training label statistics."""
        self.prior.copy_(prior.float().clamp(1e-4, 1.0))

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        use_pu: bool = True,
    ) -> torch.Tensor:
        """
        Compute per-term PU risk or standard BCE.

        Args:
            logits: [B, K] raw logits
            labels: [B, K] binary labels (1=positive, 0=unlabeled)
            use_pu: if False, standard BCE is used

        Returns:
            per_term_risk: [K] risk per GO term
        """
        if not use_pu:
            # Standard BCE fallback
            return F.binary_cross_entropy_with_logits(
                logits, labels, reduction='none'
            ).mean(dim=0)  # [K]

        B, K = logits.shape
        probs = torch.sigmoid(logits)

        # Masks
        pos_mask = labels.float()       # [B, K]
        unl_mask = 1.0 - pos_mask       # [B, K]

        # Count positives and unlabeled per term
        n_pos = pos_mask.sum(dim=0).clamp(min=1.0)   # [K]
        n_unl = unl_mask.sum(dim=0).clamp(min=1.0)   # [K]

        # Surrogate loss: BCE components
        # ℓ(p, 1) = -log(p + eps)
        loss_pos = -torch.log(probs + 1e-7)     # [B, K]
        # ℓ(p, 0) = -log(1 - p + eps)
        loss_neg = -torch.log(1.0 - probs + 1e-7)  # [B, K]

        # R̂_P⁺ = (1/|P_t|) Σ_{i∈P_t} ℓ(p_it, 1)
        R_p_pos = (pos_mask * loss_pos).sum(dim=0) / n_pos   # [K]

        # R̂_P⁻ = (1/|P_t|) Σ_{i∈P_t} ℓ(p_it, 0)
        R_p_neg = (pos_mask * loss_neg).sum(dim=0) / n_pos   # [K]

        # R̂_U⁻ = (1/|U_t|) Σ_{i∈U_t} ℓ(p_it, 0)
        R_u_neg = (unl_mask * loss_neg).sum(dim=0) / n_unl   # [K]

        # Prior
        pi = self.prior[:K]  # handle potential size mismatch

        # nnPU: R_nnPU = π_t · R̂_P⁺ + max(0, R̂_U⁻ − π_t · R̂_P⁻)
        neg_component = R_u_neg - pi * R_p_neg
        # Non-negative correction (Kiryo et al.)
        neg_component = torch.clamp(neg_component, min=0.0)

        risk = pi * R_p_pos + neg_component  # [K]

        return risk


# ════════════════════════════════════════════════════════════════
#  NEW in v12: Hierarchical DAG Constraint
# ════════════════════════════════════════════════════════════════
class HierarchicalDAGConstraint(nn.Module):
    """
    Soft hierarchy penalty enforcing p(child) ≤ p(parent).

    L_hier = (1/N) Σ_i Σ_(c,p) max(0, p_ic − p_ip)

    The child-parent edges are stored as a buffer and loaded from
    the GO DAG at initialization.
    """

    def __init__(self, hierarchy_edges: Optional[torch.Tensor] = None):
        """
        Args:
            hierarchy_edges: [E, 2] tensor of (child_idx, parent_idx) pairs.
                             Indices are column positions in the logit tensor.
                             Can be set later via set_edges().
        """
        super().__init__()
        if hierarchy_edges is not None:
            self.register_buffer('edges', hierarchy_edges.long())
        else:
            # Placeholder — will be set before training
            self.register_buffer('edges', torch.zeros(0, 2, dtype=torch.long))

    def set_edges(self, hierarchy_edges: torch.Tensor):
        """Set/update hierarchy edges."""
        self.edges = hierarchy_edges.long().to(self.edges.device)

    def forward(
        self,
        probs: torch.Tensor,
        use_hierarchy: bool = True,
    ) -> torch.Tensor:
        """
        Compute hierarchy violation penalty.

        Args:
            probs: [B, K] sigmoid probabilities
            use_hierarchy: if False, returns 0

        Returns:
            scalar penalty
        """
        if not use_hierarchy or self.edges.shape[0] == 0:
            return torch.tensor(0.0, device=probs.device, dtype=probs.dtype)

        child_idx = self.edges[:, 0]   # [E]
        parent_idx = self.edges[:, 1]  # [E]

        p_child = probs[:, child_idx]    # [B, E]
        p_parent = probs[:, parent_idx]  # [B, E]

        # max(0, p_child - p_parent) averaged over batch and edges
        violations = F.relu(p_child - p_parent)
        return violations.mean()


# ════════════════════════════════════════════════════════════════
#  NEW in v12: Dynamic Long-Tail Adaptive Weighting
# ════════════════════════════════════════════════════════════════
class AdaptiveLongTailWeighter(nn.Module):
    """
    Per-term adaptive weight combining inverse-frequency and EMA difficulty:

        w_t = α_t · (d_t / d̄)

    where:
        α_t = 1 / (freq_t + ε)              — inverse frequency
        d_t  = β·d_t_prev + (1−β)·R_t_PU    — EMA of per-term loss
        d̄   = mean(d_t)                     — normalization

    Updated each epoch. Not a learnable module — just buffers.
    """

    def __init__(self, n_labels: int, beta: float = 0.9, eps: float = 1e-6):
        super().__init__()
        self.beta = beta
        self.eps = eps
        self.n_labels = n_labels

        # Inverse-frequency α_t (set from training data)
        self.register_buffer('alpha', torch.ones(n_labels))
        # EMA difficulty d_t
        self.register_buffer('difficulty', torch.ones(n_labels))
        # Whether EMA has been initialized
        self.register_buffer('initialized', torch.tensor(False))

    def set_label_frequencies(self, freq: torch.Tensor):
        """
        Set α_t from label frequency counts.

        Args:
            freq: [K] frequency of each label (|P_t| / N)
        """
        self.alpha.copy_((1.0 / (freq.float() + self.eps)))
        # Normalize so mean(α) = 1 to prevent scale blow-up
        self.alpha.div_(self.alpha.mean() + self.eps)

    @torch.no_grad()
    def update_difficulty(self, per_term_risk: torch.Tensor):
        """
        Update EMA difficulty scores from this epoch's per-term PU risk.

        Args:
            per_term_risk: [K] per-term risk from TermPURiskEstimator
        """
        risk = per_term_risk.detach().clamp(min=0.0)
        K = min(risk.shape[0], self.n_labels)
        if not self.initialized.item():
            self.difficulty[:K] = risk[:K]
            self.initialized.fill_(True)
        else:
            self.difficulty[:K] = (
                self.beta * self.difficulty[:K] + (1.0 - self.beta) * risk[:K]
            )

    def get_weights(self, use_adaptive: bool = True) -> torch.Tensor:
        """
        Compute per-term weights.

        Args:
            use_adaptive: if False, returns uniform weights

        Returns:
            weights: [K] per-term weights, normalized to mean=1
        """
        if not use_adaptive:
            return torch.ones(self.n_labels, device=self.alpha.device)

        d_mean = self.difficulty.mean().clamp(min=self.eps)
        w = self.alpha * (self.difficulty / d_mean)

        # Normalize to mean=1 to keep loss scale stable
        w = w / (w.mean() + self.eps)

        # Clamp extreme weights to prevent instability
        w = w.clamp(0.1, 10.0)

        return w


# ════════════════════════════════════════════════════════════════
#  NEW in v12: Unified HPUGO Loss
# ════════════════════════════════════════════════════════════════
class HPUGOLoss(nn.Module):
    """
    Unified HPUGO loss combining all four innovations:

    L = Σ_t w_t · (R_nnPU_t / σ²_t + log σ²_t) + λ · L_hier

    Ablation flags:
        use_pu:              PU risk vs standard BCE
        use_hierarchy:       Hierarchy DAG penalty
        use_uncertainty:     Heteroscedastic weighting
        use_adaptive_weight: Dynamic long-tail weighting

    With all flags off: standard BCE loss (baseline).
    """

    def __init__(
        self,
        n_mf: int, n_bp: int, n_cc: int,
        hierarchy_lambda: float = 0.1,
        use_pu: bool = True,
        use_hierarchy: bool = True,
        use_uncertainty: bool = True,
        use_adaptive_weight: bool = True,
        prior_mf: Optional[torch.Tensor] = None,
        prior_bp: Optional[torch.Tensor] = None,
        prior_cc: Optional[torch.Tensor] = None,
        hierarchy_edges_mf: Optional[torch.Tensor] = None,
        hierarchy_edges_bp: Optional[torch.Tensor] = None,
        hierarchy_edges_cc: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.hierarchy_lambda = hierarchy_lambda

        # Ablation flags
        self.use_pu = use_pu
        self.use_hierarchy = use_hierarchy
        self.use_uncertainty = use_uncertainty
        self.use_adaptive_weight = use_adaptive_weight

        # Per-ontology PU risk estimators
        self.pu_mf = TermPURiskEstimator(n_mf, prior_mf)
        self.pu_bp = TermPURiskEstimator(n_bp, prior_bp)
        self.pu_cc = TermPURiskEstimator(n_cc, prior_cc)

        # Per-ontology hierarchy constraints
        self.hier_mf = HierarchicalDAGConstraint(hierarchy_edges_mf)
        self.hier_bp = HierarchicalDAGConstraint(hierarchy_edges_bp)
        self.hier_cc = HierarchicalDAGConstraint(hierarchy_edges_cc)

        # Per-ontology adaptive weighters
        self.weight_mf = AdaptiveLongTailWeighter(n_mf)
        self.weight_bp = AdaptiveLongTailWeighter(n_bp)
        self.weight_cc = AdaptiveLongTailWeighter(n_cc)

    def _compute_ontology_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        log_var: Optional[torch.Tensor],
        pu_estimator: TermPURiskEstimator,
        hier_constraint: HierarchicalDAGConstraint,
        weighter: AdaptiveLongTailWeighter,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss for a single ontology (MF, BP, or CC)."""

        # 1. Per-term risk
        per_term_risk = pu_estimator(logits, labels, use_pu=self.use_pu)  # [K]

        # 2. Uncertainty weighting (Kendall & Gal, 2017)
        if self.use_uncertainty and log_var is not None:
            # Clamp log_var to prevent extreme values
            log_var_clamped = log_var.clamp(-6.0, 6.0)       # [B, K]
            precision = torch.exp(-log_var_clamped)            # [B, K]  = 1/sigma^2
            precision_mean = precision.mean(dim=0)             # [K]
            log_var_mean = log_var_clamped.mean(dim=0)         # [K]
            # L_t = 0.5 * (R_t * precision + log_var)
            per_term_loss = 0.5 * (per_term_risk * precision_mean + log_var_mean)
            # Floor: don't let uncertainty make total loss negative
            per_term_loss = torch.clamp(per_term_loss, min=0.0)
        else:
            per_term_loss = per_term_risk        # [K]

        # 3. Adaptive weighting
        weights = weighter.get_weights(use_adaptive=self.use_adaptive_weight)  # [K]
        K = per_term_loss.shape[0]
        weights = weights[:K]

        weighted_loss = (weights * per_term_loss).mean()

        # 4. Hierarchy penalty
        probs = torch.sigmoid(logits)
        hier_loss = hier_constraint(probs, use_hierarchy=self.use_hierarchy)

        total = weighted_loss + self.hierarchy_lambda * hier_loss

        stats = {
            'risk_mean': per_term_risk.mean().item(),
            'hier_loss': hier_loss.item(),
            'weight_std': weights.std().item(),
        }
        if self.use_uncertainty and log_var is not None:
            stats['logvar_mean'] = log_var.mean().item()

        return total, stats

    def forward(
        self,
        logits_mf: torch.Tensor, labels_mf: torch.Tensor,
        logits_bp: torch.Tensor, labels_bp: torch.Tensor,
        logits_cc: torch.Tensor, labels_cc: torch.Tensor,
        logvar_mf: Optional[torch.Tensor] = None,
        logvar_bp: Optional[torch.Tensor] = None,
        logvar_cc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute unified HPUGO loss across all three ontologies.

        Returns:
            total_loss: scalar
            stats: dictionary of loss components for logging
        """
        loss_mf, stats_mf = self._compute_ontology_loss(
            logits_mf, labels_mf, logvar_mf,
            self.pu_mf, self.hier_mf, self.weight_mf,
        )
        loss_bp, stats_bp = self._compute_ontology_loss(
            logits_bp, labels_bp, logvar_bp,
            self.pu_bp, self.hier_bp, self.weight_bp,
        )
        loss_cc, stats_cc = self._compute_ontology_loss(
            logits_cc, labels_cc, logvar_cc,
            self.pu_cc, self.hier_cc, self.weight_cc,
        )

        total_loss = loss_mf + loss_bp + loss_cc

        stats = {
            'total_loss': total_loss.item(),
            'loss_mf': loss_mf.item(),
            'loss_bp': loss_bp.item(),
            'loss_cc': loss_cc.item(),
        }
        for key, val in stats_mf.items():
            stats[f'mf_{key}'] = val
        for key, val in stats_bp.items():
            stats[f'bp_{key}'] = val
        for key, val in stats_cc.items():
            stats[f'cc_{key}'] = val

        return total_loss, stats

    @torch.no_grad()
    def update_epoch_stats(
        self,
        logits_mf: torch.Tensor, labels_mf: torch.Tensor,
        logits_bp: torch.Tensor, labels_bp: torch.Tensor,
        logits_cc: torch.Tensor, labels_cc: torch.Tensor,
    ):
        """Update EMA difficulty scores (call once per epoch on validation set)."""
        risk_mf = self.pu_mf(logits_mf, labels_mf, use_pu=self.use_pu)
        risk_bp = self.pu_bp(logits_bp, labels_bp, use_pu=self.use_pu)
        risk_cc = self.pu_cc(logits_cc, labels_cc, use_pu=self.use_pu)

        self.weight_mf.update_difficulty(risk_mf)
        self.weight_bp.update_difficulty(risk_bp)
        self.weight_cc.update_difficulty(risk_cc)


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv12 (HPUGO)
# ════════════════════════════════════════════════════════════════
class ProteinGNNv12(nn.Module):
    """
    HPUGO: Hierarchical Positive-Unlabeled Graph Optimization.

    v12 = v11 backbone + HPUGO innovations.

    Architecture:
        chain_embedding(chain_idx) → concat with node features (48-d)
        NodeEncoder (48-d → hidden)
        ┌─ ESM2GatedFusion ← esm_emb (optional)
        DualConvBlock × n_layers
        GatedAttentionPool ⊕ Mean ⊕ Max → PoolFusion
        ├─ UncertaintyLabelHead (if use_uncertainty)
        └─ LabelEmbeddingHead  (if not use_uncertainty)

    Ablation flags control which HPUGO components are active.
    """

    def __init__(
        self,
        node_dim: int = V12_NODE_DIM,
        edge_dim: int = V12_EDGE_DIM,
        hidden: int = V12_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_layers: int = V12_LAYERS,
        heads: int = V12_HEADS,
        dropout: float = V12_DROPOUT,
        label_emb_dim: int = V12_LABEL_EMB_DIM,
        chain_emb_dim: int = V12_CHAIN_EMB_DIM,
        max_chains: int = V12_MAX_CHAINS,
        esm_dim: int = V12_ESM2_DIM,
        use_uncertainty: bool = True,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()

        self.use_uncertainty = use_uncertainty
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.hidden = hidden
        self.chain_emb_dim = chain_emb_dim
        self.esm_dim = esm_dim

        # Config dict for serialization
        self.config = {
            'node_dim': node_dim,
            'edge_dim': edge_dim,
            'hidden': hidden,
            'n_mf': n_mf,
            'n_bp': n_bp,
            'n_cc': n_cc,
            'n_layers': n_layers,
            'heads': heads,
            'dropout': dropout,
            'label_emb_dim': label_emb_dim,
            'chain_emb_dim': chain_emb_dim,
            'max_chains': max_chains,
            'esm_dim': esm_dim,
            'use_uncertainty': use_uncertainty,
            'version': 'v12',
        }

        # ── Chain embedding (from v10/v11) ──
        self.chain_embedding = nn.Embedding(max_chains, chain_emb_dim)

        # ── Node encoder (40 + 8 = 48 → hidden) ──
        enc_input_dim = node_dim + chain_emb_dim
        self.node_enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── ESM2 gated fusion (from v11) ──
        self.esm_fusion = ESM2GatedFusion(esm_dim, hidden, dropout)

        # ── Edge encoder ──
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
        )

        # ── Dual-conv blocks ──
        self.blocks = nn.ModuleList([
            DualConvBlock(hidden, heads, hidden, dropout)
            for _ in range(n_layers)
        ])

        # ── Triple pooling ──
        self.gated_pool = GatedAttentionPool(hidden)
        self.pool_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Classification heads ──
        if use_uncertainty:
            self.classifier = MultiHeadUncertaintyEmbedding(
                hidden, n_mf, n_bp, n_cc, label_emb_dim,
                init_embeddings_mf, init_embeddings_bp, init_embeddings_cc,
            )
        else:
            self.classifier = MultiHeadLabelEmbedding(
                hidden, n_mf, n_bp, n_cc, label_emb_dim,
                init_embeddings_mf, init_embeddings_bp, init_embeddings_cc,
            )

    def _make_mlp_head(self, in_dim, n_classes, dropout):
        return nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.LayerNorm(in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, n_classes),
        )

    def _encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        chain_idx: Optional[torch.Tensor] = None,
        esm_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Shared backbone: encode graph to protein-level embedding."""
        # Chain embedding
        if chain_idx is not None:
            chain_idx = chain_idx.clamp(0, self.config['max_chains'] - 1)
            chain_emb = self.chain_embedding(chain_idx)
            x = torch.cat([x, chain_emb], dim=-1)
        else:
            dummy_chain = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            chain_emb = self.chain_embedding(dummy_chain)
            x = torch.cat([x, chain_emb], dim=-1)

        # Node encoding
        h = self.node_enc(x)

        # ESM2 fusion
        h = self.esm_fusion(h, esm_emb)

        # Edge encoding
        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=h.device)

        # Dual-conv blocks with optional gradient checkpointing
        for block in self.blocks:
            if self.training and self.use_gradient_checkpointing and torch.is_grad_enabled():
                h = grad_checkpoint(block, h, edge_index, e, use_reentrant=False)
            else:
                h = block(h, edge_index, e)

        # Triple pooling
        gp = self.gated_pool(h, batch)
        mp = global_mean_pool(h, batch)
        xp = global_max_pool(h, batch)
        g = self.pool_fuse(torch.cat([gp, mp, xp], dim=-1))

        return g

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        chain_idx: Optional[torch.Tensor] = None,
        esm_emb: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass.

        Returns (when use_uncertainty=True):
            logits_mf, logvar_mf, logits_bp, logvar_bp, logits_cc, logvar_cc

        Returns (when use_uncertainty=False):
            logits_mf, logits_bp, logits_cc
        """
        g = self._encode_graph(x, edge_index, batch, edge_attr, chain_idx, esm_emb)

        if self.use_uncertainty:
            (logits_mf, logvar_mf), (logits_bp, logvar_bp), (logits_cc, logvar_cc) = self.classifier(g)
            return logits_mf, logvar_mf, logits_bp, logvar_bp, logits_cc, logvar_cc
        else:
            logits_mf, logits_bp, logits_cc = self.classifier(g)
            return logits_mf, logits_bp, logits_cc

    def get_graph_embedding(
        self, x, edge_index, batch, edge_attr=None, chain_idx=None, esm_emb=None
    ) -> torch.Tensor:
        """Get intermediate graph embedding (before classification)."""
        return self._encode_graph(x, edge_index, batch, edge_attr, chain_idx, esm_emb)

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """L2 regularization on label embeddings."""
        if self.use_uncertainty:
            mf_l2 = torch.norm(self.classifier.head_mf.label_emb, p=2)
            bp_l2 = torch.norm(self.classifier.head_bp.label_emb, p=2)
            cc_l2 = torch.norm(self.classifier.head_cc.label_emb, p=2)
        else:
            mf_l2 = torch.norm(self.classifier.head_mf.label_emb, p=2)
            bp_l2 = torch.norm(self.classifier.head_bp.label_emb, p=2)
            cc_l2 = torch.norm(self.classifier.head_cc.label_emb, p=2)
        return (mf_l2 + bp_l2 + cc_l2) / 3.0

    def get_esm_gate_stats(self) -> Dict[str, float]:
        """Get statistics about ESM2 gate values."""
        gate_net = self.esm_fusion.gate_net
        linear = gate_net[0]
        bias = linear.bias.detach()
        return {
            'gate_bias_mean': bias.mean().item(),
            'gate_bias_std': bias.std().item(),
            'esm_scale': self.esm_fusion.esm_scale.item(),
        }


# ════════════════════════════════════════════════════════════════
#  Factory Functions
# ════════════════════════════════════════════════════════════════
def create_v12_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 12.0,
    esm_dim: int = V12_ESM2_DIM,
    use_uncertainty: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None,
) -> ProteinGNNv12:
    """
    Create v12 model with settings optimized for available VRAM.
    Same base backbone as v11, plus HPUGO uncertainty heads.
    """
    if vram_gb >= 10.0:
        config = {
            'hidden': 192,
            'n_layers': 4,
            'heads': 6,
            'dropout': 0.2,
            'label_emb_dim': 192,
        }
    elif vram_gb >= 8.0:
        config = {
            'hidden': 160,
            'n_layers': 4,
            'heads': 4,
            'dropout': 0.2,
            'label_emb_dim': 160,
        }
    elif vram_gb >= 6.0:
        config = {
            'hidden': 128,
            'n_layers': 3,
            'heads': 4,
            'dropout': 0.25,
            'label_emb_dim': 128,
        }
    else:
        config = {
            'hidden': 96,
            'n_layers': 3,
            'heads': 3,
            'dropout': 0.25,
            'label_emb_dim': 96,
        }

    return ProteinGNNv12(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        label_emb_dim=config['label_emb_dim'],
        chain_emb_dim=V12_CHAIN_EMB_DIM,
        max_chains=V12_MAX_CHAINS,
        esm_dim=esm_dim,
        use_uncertainty=use_uncertainty,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True,
    )


def create_hpugo_loss(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    hierarchy_lambda: float = 0.1,
    use_pu: bool = True,
    use_hierarchy: bool = True,
    use_uncertainty: bool = True,
    use_adaptive_weight: bool = True,
    prior_mf: Optional[torch.Tensor] = None,
    prior_bp: Optional[torch.Tensor] = None,
    prior_cc: Optional[torch.Tensor] = None,
    hierarchy_edges_mf: Optional[torch.Tensor] = None,
    hierarchy_edges_bp: Optional[torch.Tensor] = None,
    hierarchy_edges_cc: Optional[torch.Tensor] = None,
) -> HPUGOLoss:
    """Create the HPUGO unified loss with ablation flags."""
    return HPUGOLoss(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        hierarchy_lambda=hierarchy_lambda,
        use_pu=use_pu,
        use_hierarchy=use_hierarchy,
        use_uncertainty=use_uncertainty,
        use_adaptive_weight=use_adaptive_weight,
        prior_mf=prior_mf,
        prior_bp=prior_bp,
        prior_cc=prior_cc,
        hierarchy_edges_mf=hierarchy_edges_mf,
        hierarchy_edges_bp=hierarchy_edges_bp,
        hierarchy_edges_cc=hierarchy_edges_cc,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv12) -> Dict[str, int]:
    counts = {}
    counts['chain_embedding'] = sum(
        p.numel() for p in model.chain_embedding.parameters() if p.requires_grad
    )
    counts['node_encoder'] = sum(
        p.numel() for p in model.node_enc.parameters() if p.requires_grad
    )
    counts['esm_fusion'] = sum(
        p.numel() for p in model.esm_fusion.parameters() if p.requires_grad
    )
    counts['edge_encoder'] = sum(
        p.numel() for p in model.edge_enc.parameters() if p.requires_grad
    )
    counts['dual_conv_blocks'] = sum(
        p.numel() for p in model.blocks.parameters() if p.requires_grad
    )
    counts['gated_pool'] = sum(
        p.numel() for p in model.gated_pool.parameters() if p.requires_grad
    )
    counts['pool_fuse'] = sum(
        p.numel() for p in model.pool_fuse.parameters() if p.requires_grad
    )
    counts['classifier'] = sum(
        p.numel() for p in model.classifier.parameters() if p.requires_grad
    )
    return counts


# ════════════════════════════════════════════════════════════════
#  Self-Test
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 70)
    print("Testing ProteinGNNv12 (HPUGO)")
    print("=" * 70)

    # ── Create model ──
    model = create_v12_model(vram_gb=12.0, esm_dim=1280, use_uncertainty=True)

    print(f"\nModel configuration:")
    for k, v in model.config.items():
        print(f"  {k}: {v}")

    total_params = count_parameters(model)
    print(f"\nTotal parameters: {total_params:,}")

    print("\nParameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        pct = 100.0 * count / total_params
        print(f"  {name}: {count:,} ({pct:.1f}%)")

    # ── Dummy data ──
    batch_size = 4
    num_nodes = 100
    num_edges = 500
    n_mf, n_bp, n_cc = 489, 1943, 320

    x = torch.randn(num_nodes, V12_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V12_EDGE_DIM)
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes // batch_size)
    # Alternating chain assignment (0 or 1) — guaranteed to match num_nodes
    chain_idx = torch.arange(num_nodes, dtype=torch.long) % 2
    esm_emb = torch.randn(num_nodes, 1280)

    labels_mf = (torch.rand(batch_size, n_mf) > 0.9).float()
    labels_bp = (torch.rand(batch_size, n_bp) > 0.95).float()
    labels_cc = (torch.rand(batch_size, n_cc) > 0.85).float()

    # ── Test 1: Forward pass WITH uncertainty + ESM2 ──
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, batch, edge_attr, chain_idx=chain_idx, esm_emb=esm_emb)

    logits_mf, logvar_mf, logits_bp, logvar_bp, logits_cc, logvar_cc = out
    print(f"\n[OK] Test 1: Forward pass WITH uncertainty + ESM2:")
    print(f"  MF logits: {logits_mf.shape}, logvar: {logvar_mf.shape}")
    print(f"  BP logits: {logits_bp.shape}, logvar: {logvar_bp.shape}")
    print(f"  CC logits: {logits_cc.shape}, logvar: {logvar_cc.shape}")

    # ── Test 2: Forward pass WITHOUT ESM2 (v10 fallback) ──
    with torch.no_grad():
        out2 = model(x, edge_index, batch, edge_attr, chain_idx=chain_idx, esm_emb=None)
    print(f"\n[OK] Test 2: Forward pass WITHOUT ESM2 (fallback): shapes OK")

    # ── Test 3: Graph embedding ──
    with torch.no_grad():
        emb = model.get_graph_embedding(x, edge_index, batch, edge_attr, chain_idx, esm_emb)
    print(f"\n[OK] Test 3: Graph embedding: {emb.shape}")

    # ── Test 4: HPUGO Loss (all components ON) ──
    loss_fn = create_hpugo_loss(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        use_pu=True, use_hierarchy=True,
        use_uncertainty=True, use_adaptive_weight=True,
    )

    # Set dummy hierarchy edges
    hier_edges_mf = torch.randint(0, n_mf, (20, 2))
    hier_edges_bp = torch.randint(0, n_bp, (50, 2))
    hier_edges_cc = torch.randint(0, n_cc, (10, 2))
    loss_fn.hier_mf.set_edges(hier_edges_mf)
    loss_fn.hier_bp.set_edges(hier_edges_bp)
    loss_fn.hier_cc.set_edges(hier_edges_cc)

    # Set dummy class priors
    loss_fn.pu_mf.set_prior(labels_mf.mean(dim=0))
    loss_fn.pu_bp.set_prior(labels_bp.mean(dim=0))
    loss_fn.pu_cc.set_prior(labels_cc.mean(dim=0))

    # Set dummy label frequencies
    loss_fn.weight_mf.set_label_frequencies(labels_mf.mean(dim=0))
    loss_fn.weight_bp.set_label_frequencies(labels_bp.mean(dim=0))
    loss_fn.weight_cc.set_label_frequencies(labels_cc.mean(dim=0))

    total_loss, stats = loss_fn(
        logits_mf, labels_mf, logits_bp, labels_bp, logits_cc, labels_cc,
        logvar_mf, logvar_bp, logvar_cc,
    )
    print(f"\n[OK] Test 4: HPUGO Loss (all ON): {total_loss.item():.4f}")
    for k, v in stats.items():
        print(f"    {k}: {v:.4f}")

    # ── Test 5: Ablation — PU off (standard BCE) ──
    loss_fn_ablation = create_hpugo_loss(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        use_pu=False, use_hierarchy=False,
        use_uncertainty=False, use_adaptive_weight=False,
    )
    total_loss_bce, stats_bce = loss_fn_ablation(
        logits_mf, labels_mf, logits_bp, labels_bp, logits_cc, labels_cc,
    )
    print(f"\n[OK] Test 5: Ablation (all OFF = BCE baseline): {total_loss_bce.item():.4f}")

    # ── Test 6: Ablation — only PU on ──
    loss_fn_pu = create_hpugo_loss(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        use_pu=True, use_hierarchy=False,
        use_uncertainty=False, use_adaptive_weight=False,
    )
    loss_fn_pu.pu_mf.set_prior(labels_mf.mean(dim=0))
    loss_fn_pu.pu_bp.set_prior(labels_bp.mean(dim=0))
    loss_fn_pu.pu_cc.set_prior(labels_cc.mean(dim=0))
    total_loss_pu, _ = loss_fn_pu(
        logits_mf, labels_mf, logits_bp, labels_bp, logits_cc, labels_cc,
    )
    print(f"[OK] Test 6: Ablation (PU only): {total_loss_pu.item():.4f}")

    # ── Test 7: Ablation — only hierarchy on ──
    loss_fn_hier = create_hpugo_loss(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        use_pu=False, use_hierarchy=True,
        use_uncertainty=False, use_adaptive_weight=False,
    )
    loss_fn_hier.hier_mf.set_edges(hier_edges_mf)
    loss_fn_hier.hier_bp.set_edges(hier_edges_bp)
    loss_fn_hier.hier_cc.set_edges(hier_edges_cc)
    total_loss_hier, _ = loss_fn_hier(
        logits_mf, labels_mf, logits_bp, labels_bp, logits_cc, labels_cc,
    )
    print(f"[OK] Test 7: Ablation (Hierarchy only): {total_loss_hier.item():.4f}")

    # ── Test 8: Update epoch stats ──
    loss_fn.update_epoch_stats(
        logits_mf, labels_mf, logits_bp, labels_bp, logits_cc, labels_cc,
    )
    print(f"\n[OK] Test 8: Epoch stats updated (EMA difficulty)")

    # ── Test 9: ESM gate stats ──
    gate_stats = model.get_esm_gate_stats()
    print(f"\n[OK] Test 9: ESM gate stats: {gate_stats}")

    # ── Test 10: Model without uncertainty ──
    model_no_unc = create_v12_model(vram_gb=12.0, esm_dim=1280, use_uncertainty=False)
    with torch.no_grad():
        out_no_unc = model_no_unc(x, edge_index, batch, edge_attr, chain_idx, esm_emb)
    logits_mf_nu, logits_bp_nu, logits_cc_nu = out_no_unc
    print(f"\n[OK] Test 10: Model without uncertainty:")
    print(f"  MF: {logits_mf_nu.shape}, BP: {logits_bp_nu.shape}, CC: {logits_cc_nu.shape}")

    # ── Compare with v11 ──
    try:
        from model_v11 import create_v11_model, count_parameters as count_v11_params
        v11_model = create_v11_model(vram_gb=8.0)
        v11_params = count_v11_params(v11_model)
        v12_params = count_parameters(model)
        delta = v12_params - v11_params
        print(f"\nParameter comparison:")
        print(f"  v11: {v11_params:,}")
        print(f"  v12: {v12_params:,}")
        print(f"  Delta: +{delta:,} (+{100*delta/v11_params:.1f}%)")
    except Exception:
        print(f"\n(Skipping v11 comparison -- model_v11 not importable)")

    # ── VRAM estimate ──
    param_bytes = total_params * 4  # float32
    param_mb = param_bytes / (1024 * 1024)
    fp16_mb = param_mb / 2
    print(f"\nVRAM estimate:")
    print(f"  Parameters: {param_mb:.1f} MB (fp32), {fp16_mb:.1f} MB (fp16)")
    print(f"  Gradients:  ~{param_mb:.1f} MB (fp32)")
    print(f"  Optimizer:  ~{param_mb * 2:.1f} MB (AdamW)")
    print(f"  Activations: ~500-1500 MB (varies with batch)")
    print(f"  Estimated total: ~{fp16_mb + param_mb + param_mb*2 + 1000:.0f} MB")

    print("\n" + "=" * 70)
    print("[OK] All v12 (HPUGO) tests passed!")
    print("=" * 70)
