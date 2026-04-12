"""
Loss Functions for v15.

Losses (in order of application):
  1. EnhancedHierarchicalLoss     — BP-specific, margin=0.03, weight=0.10
  2. DifferentiableFmaxLoss       — DPFS, BP only, weight ramped 0→0.10
  3. ICSemanticErrorLoss           — FN-only IC-weighted, BP+MF, weight=0.10
  4. OWASemanticToleranceLoss      — open-world negative tolerance, BP+MF, weight=0.10/0.08
  5. CrossOntologyCouplingLoss     — MF→CC, MF→BP rules, weight=0.02
  6. HomomericCCConsistencyLoss    — pairwise chain logit-L2 (soft homomer gate), weight=0.05
  7. ChainHeadBCELoss              — supervised chain-level broad CC head, weight=0.10

NOTE: All losses are separate nn.Module objects.
      The original HierarchicalConsistencyLoss (from go_hierarchy.py) is kept for MF and CC
      at weight=0.05. EnhancedHierarchicalLoss REPLACES it for BP (not stacked on top).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


# ════════════════════════════════════════════════════════════════
#  1. Enhanced Hierarchical Loss (BP replacement)
# ════════════════════════════════════════════════════════════════

class EnhancedHierarchicalLoss(nn.Module):
    """
    Penalizes P(child) > P(parent) - margin in the GO DAG.

    Compared to HierarchicalConsistencyLoss (margin=0.0, weight=0.05):
      - margin=0.03: fires even when child < parent but gap < 3% (enforces a comfortable gap)
      - weight=0.10: stronger but not overwhelming

    Used as REPLACEMENT for HierarchicalConsistencyLoss on BP only.
    MF and CC keep the original loss at weight=0.05, margin=0.0.
    """

    def __init__(
        self,
        child_indices: np.ndarray,
        parent_indices: np.ndarray,
        weight: float = 0.10,
        margin: float = 0.03,
    ):
        super().__init__()
        self.weight = weight
        self.margin = margin
        if len(child_indices) > 0:
            self.register_buffer('child_idx', torch.from_numpy(child_indices).long())
            self.register_buffer('parent_idx', torch.from_numpy(parent_indices).long())
            self.has_edges = True
        else:
            self.has_edges = False
        print(f"  EnhancedHierarchicalLoss: {len(child_indices)} edges, "
              f"weight={weight}, margin={margin}")

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.has_edges:
            return torch.zeros(1, device=logits.device).squeeze()
        probs = torch.sigmoid(logits)
        child_p = probs[:, self.child_idx]    # [B, E]
        parent_p = probs[:, self.parent_idx]  # [B, E]
        violation = torch.clamp(child_p - parent_p + self.margin, min=0.0)
        return self.weight * (violation ** 2).mean()


# ════════════════════════════════════════════════════════════════
#  2. Differentiable Per-Class Fmax Surrogate (DPFS)
# ════════════════════════════════════════════════════════════════

class DifferentiableFmaxLoss(nn.Module):
    """
    Soft F1 surrogate, averaged over classes present in the batch.

    Loss = weight * (1 - mean_c(soft_F1_c))

    Only computed for classes with ≥ min_positives positive examples in the batch
    to avoid numerically ill-conditioned updates for empty classes.

    IMPORTANT: Use a warm-up schedule in the training loop:
        loss.weight = min(target_weight, target_weight * epoch / warmup_epochs)
    This prevents DPFS dominating early training before the model has learned anything.
    """

    def __init__(self, weight: float = 0.10, eps: float = 1e-6, min_positives: int = 1):
        super().__init__()
        self.weight = weight  # mutable — caller updates it each epoch for warm-up
        self.eps = eps
        self.min_positives = min_positives

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pos_counts = labels.sum(dim=0)              # [C]
        mask = pos_counts >= self.min_positives     # [C] bool

        if mask.sum() == 0:
            return torch.zeros(1, device=logits.device).squeeze()

        p = probs[:, mask].float()  # [B, C_valid]  — force fp32 under AMP
        y = labels[:, mask].float()

        soft_tp = (y * p).sum(dim=0)                      # [C_valid]
        soft_fp = ((1 - y) * p).sum(dim=0)
        soft_fn = (y * (1 - p)).sum(dim=0)

        soft_f1 = (2 * soft_tp) / (2 * soft_tp + soft_fp + soft_fn + self.eps)
        return self.weight * (1.0 - soft_f1.mean())


# ════════════════════════════════════════════════════════════════
#  3. IC Semantic Error Loss — FN side only
# ════════════════════════════════════════════════════════════════

class ICSemanticErrorLoss(nn.Module):
    """
    Penalizes false negatives proportionally to the IC of the missed term.

    Specific GO terms (high IC) are more important to predict correctly.
    Broad/root terms (low IC) are penalized less when missed.

    ONLY applied to false negatives (positive labels where prediction is low).
    The negative side is handled separately by OWASemanticToleranceLoss.

    FN loss: labels * IC_weights * (1 - sigmoid(logits))^2
    """

    def __init__(
        self,
        ic_weights: np.ndarray,
        weight: float = 0.10,
    ):
        super().__init__()
        self.weight = weight
        self.register_buffer('ic_weights', torch.from_numpy(ic_weights).float())  # [C]

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).float()
        # False negative: annotated term predicted with low prob
        fn_loss = (labels.float()
                   * self.ic_weights.unsqueeze(0)
                   * (1 - probs).clamp(min=0) ** 2)
        return self.weight * fn_loss.mean()


# ════════════════════════════════════════════════════════════════
#  4. Open World Assumption Semantic Tolerance Loss
# ════════════════════════════════════════════════════════════════

class OWASemanticToleranceLoss(nn.Module):
    """
    Adaptive tolerance for unannotated GO terms.

    Missing annotations in nrPDB-GO do NOT mean the function is absent.
    Instead of penalizing all negative predictions equally, we allow the
    model to predict unannotated term t with probability up to:

        tolerance(b, t) = mean_{k: y_bk=1} Lin_sim(k, t)

    i.e., how semantically related t is to the known annotations of protein b.
    Predictions within that tolerance incur zero penalty.

    Loss: mean_{t: y_bt=0}  max(0, sigmoid(z_bt) - tolerance(b,t))^2

    ONLY applied to negative (unannotated) terms — complementary to IC-SEL.
    """

    def __init__(self, lin_sim_matrix: np.ndarray, weight: float = 0.10):
        super().__init__()
        self.weight = weight
        # [C, C] float32 — registered as buffer so it moves to GPU automatically
        self.register_buffer('lin_sim', torch.from_numpy(lin_sim_matrix).float())

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).float()
        labels_f = labels.float()

        # Tolerance per (protein, term): average similarity to positive labels
        # lin_sim: [C, C]; labels_f: [B, C] → [B, C]
        n_pos = labels_f.sum(dim=1, keepdim=True).clamp(min=1)
        tolerance = (labels_f @ self.lin_sim) / n_pos   # [B, C] ∈ [0, 1]

        # Apply only to negatives
        neg_mask = (labels == 0).float()
        violation = torch.clamp(probs - tolerance, min=0.0)
        loss = neg_mask * violation ** 2
        return self.weight * loss.mean()


# ════════════════════════════════════════════════════════════════
#  5. Cross-Ontology Biological Coupling Loss
# ════════════════════════════════════════════════════════════════

class CrossOntologyCouplingLoss(nn.Module):
    """
    Enforces that when a MF term is predicted with high confidence,
    the biologically implied CC or BP term should also be predicted.

    Rules are precomputed from training co-occurrences in preprocess_v15.py.
    The gate (detached) prevents back-propagating through the gate decision
    — we don't want the MF head to reduce its own confidence just to avoid
    triggering the loss.

    Violation: MF predicted high but coupled CC/BP not predicted → penalty
    """

    def __init__(
        self,
        mf_cc_rules: List[Tuple[int, int]],
        mf_bp_rules: List[Tuple[int, int]],
        weight: float = 0.02,
        gate_threshold: float = 0.3,
    ):
        super().__init__()
        self.weight = weight
        self.gate_threshold = gate_threshold

        if mf_cc_rules:
            mf_idx, cc_idx = zip(*mf_cc_rules)
            self.register_buffer('mf_cc_src', torch.tensor(list(mf_idx)).long())
            self.register_buffer('mf_cc_tgt', torch.tensor(list(cc_idx)).long())
            self._has_mf_cc = True
        else:
            self._has_mf_cc = False

        if mf_bp_rules:
            mf_idx2, bp_idx2 = zip(*mf_bp_rules)
            self.register_buffer('mf_bp_src', torch.tensor(list(mf_idx2)).long())
            self.register_buffer('mf_bp_tgt', torch.tensor(list(bp_idx2)).long())
            self._has_mf_bp = True
        else:
            self._has_mf_bp = False

        print(f"  CrossOntologyCouplingLoss: {len(mf_cc_rules)} MF→CC rules, "
              f"{len(mf_bp_rules)} MF→BP rules, weight={weight}")

    def forward(
        self,
        mf_logits: torch.Tensor,
        bp_logits: torch.Tensor,
        cc_logits: torch.Tensor,
    ) -> torch.Tensor:
        loss = torch.zeros(1, device=mf_logits.device, dtype=torch.float32)
        mf_probs = torch.sigmoid(mf_logits).float()

        if self._has_mf_cc:
            src = mf_probs[:, self.mf_cc_src]                          # [B, R]
            tgt = torch.sigmoid(cc_logits[:, self.mf_cc_tgt]).float()  # [B, R]
            gate = (src > self.gate_threshold).float().detach()        # stop gradient on gate
            violation = torch.clamp(src - tgt, min=0.0)
            loss += (gate * violation ** 2).mean()

        if self._has_mf_bp:
            src2 = mf_probs[:, self.mf_bp_src]
            tgt2 = torch.sigmoid(bp_logits[:, self.mf_bp_tgt]).float()
            gate2 = (src2 > self.gate_threshold).float().detach()
            violation2 = torch.clamp(src2 - tgt2, min=0.0)
            loss += (gate2 * violation2 ** 2).mean()

        return self.weight * loss.squeeze()


# ════════════════════════════════════════════════════════════════
#  6. Homomeric CC Consistency Loss
# ════════════════════════════════════════════════════════════════

class HomomericCCConsistencyLoss(nn.Module):
    """
    For proteins with multiple chains, enforce that chains with similar
    representations (likely homomers) predict similar CC terms.

    Uses cosine similarity of chain embeddings as a soft homomer gate —
    no preprocessing required, fully in-model.

    - Pairs with cos_sim ≈ 1.0 → full L2 penalty for disagreement (homomers)
    - Pairs with cos_sim ≈ 0.0 → no penalty (heteromers with different roles)

    Operates on LOGITS (not probabilities) for stronger gradients.
    Applied to the broad CC head output to avoid label-leakage.
    """

    def __init__(self, weight: float = 0.05):
        super().__init__()
        self.weight = weight

    def forward(
        self,
        chain_cc_logits: torch.Tensor,   # [N_chains, n_broad]
        chain_embs: torch.Tensor,         # [N_chains, hidden] — for sim gate
        chain_to_graph: torch.Tensor,     # [N_chains] int, graph index per chain
    ) -> torch.Tensor:
        device = chain_cc_logits.device
        loss = torch.zeros(1, device=device, dtype=torch.float32)
        n_valid = 0

        B = int(chain_to_graph.max().item()) + 1 if chain_to_graph.numel() > 0 else 0

        for b in range(B):
            mask = (chain_to_graph == b)
            if mask.sum() < 2:
                continue

            logits_b = chain_cc_logits[mask]   # [M, n_broad]
            embs_b = chain_embs[mask]           # [M, hidden]
            M = logits_b.size(0)

            # Cosine similarity gate — detached, no gradient through gate
            embs_norm = F.normalize(embs_b.detach(), dim=-1)
            cos_sim = (embs_norm @ embs_norm.T).clamp(min=0.0)  # [M, M], ≥0

            # Pairwise L2 on logits — upper triangle only (avoid double-counting)
            diff = logits_b.unsqueeze(1) - logits_b.unsqueeze(0)  # [M, M, n_broad]
            pairwise_l2 = (diff ** 2).mean(dim=-1)                 # [M, M]

            upper = torch.triu(
                torch.ones(M, M, device=device, dtype=torch.bool), diagonal=1
            )
            weighted = (cos_sim * pairwise_l2)[upper]
            if weighted.numel() > 0:
                loss += weighted.mean()
                n_valid += 1

        if n_valid > 0:
            loss = loss / n_valid

        return self.weight * loss.squeeze()


# ════════════════════════════════════════════════════════════════
#  7. Chain Head BCE Loss (broad CC supervision)
# ════════════════════════════════════════════════════════════════

class ChainHeadBCELoss(nn.Module):
    """
    Supervises the chain-level broad CC head using protein-level CC labels
    propagated to broad ancestor terms.

    For each chain in protein b:
        chain_broad_labels = OR over all cc labels of b that are descendants
                             of each broad CC term.

    The broad_map_matrix [n_cc, n_broad] is precomputed in preprocess_v15.py.
    It maps protein CC labels → broad CC supervision for chain heads.

    This gives the chain head a proper learning signal despite the absence
    of per-chain annotations in the dataset.
    """

    def __init__(self, broad_map_matrix: np.ndarray, weight: float = 0.10):
        super().__init__()
        self.weight = weight
        # [n_cc, n_broad] float32
        self.register_buffer('broad_map', torch.from_numpy(broad_map_matrix).float())

    def forward(
        self,
        chain_cc_logits: torch.Tensor,   # [N_chains, n_broad]
        labels_cc: torch.Tensor,          # [B, n_cc] protein-level CC labels
        chain_to_graph: torch.Tensor,     # [N_chains] graph index per chain
    ) -> torch.Tensor:
        if chain_cc_logits.numel() == 0:
            return torch.zeros(1, device=chain_cc_logits.device).squeeze()

        # Propagate protein CC labels to broad terms: [B, n_broad]
        # broad_map: [n_cc, n_broad] → matmul gives sum over annotations
        protein_broad = (labels_cc.float() @ self.broad_map).clamp(max=1.0)  # [B, n_broad]

        # Assign protein broad labels to each of its chains: [N_chains, n_broad]
        chain_broad_labels = protein_broad[chain_to_graph]  # [N_chains, n_broad]

        bce = F.binary_cross_entropy_with_logits(
            chain_cc_logits.float(),
            chain_broad_labels.float(),
            reduction='mean',
        )
        return self.weight * bce


# ════════════════════════════════════════════════════════════════
#  Shared Semantic Buffer (avoids storing lin_sim twice)
# ════════════════════════════════════════════════════════════════

class SharedSemanticBuffers(nn.Module):
    """
    Holds Lin similarity matrices as GPU buffers shared between
    ICSemanticErrorLoss and OWASemanticToleranceLoss.

    Usage:
        bufs = SharedSemanticBuffers(lin_bp, lin_mf, lin_cc)
        ic_sel_bp = ICSemanticErrorLoss(ic_bp, weight=0.10)
        owa_bp    = OWASemanticToleranceLoss.__new__(OWASemanticToleranceLoss)
        owa_bp.weight = 0.10
        owa_bp.lin_sim = bufs.lin_sim_bp   # shared reference
    """

    def __init__(
        self,
        lin_sim_bp: Optional[np.ndarray] = None,
        lin_sim_mf: Optional[np.ndarray] = None,
        lin_sim_cc: Optional[np.ndarray] = None,
    ):
        super().__init__()
        if lin_sim_bp is not None:
            self.register_buffer('lin_sim_bp', torch.from_numpy(lin_sim_bp).float())
        if lin_sim_mf is not None:
            self.register_buffer('lin_sim_mf', torch.from_numpy(lin_sim_mf).float())
        if lin_sim_cc is not None:
            self.register_buffer('lin_sim_cc', torch.from_numpy(lin_sim_cc).float())

    def make_owa(self, ontology: str, weight: float) -> 'OWASemanticToleranceLoss':
        """Create an OWA loss that references this buffer (no copy)."""
        loss = OWASemanticToleranceLoss.__new__(OWASemanticToleranceLoss)
        nn.Module.__init__(loss)
        loss.weight = weight
        buf_name = f'lin_sim_{ontology}'
        if hasattr(self, buf_name):
            # Share the buffer tensor — no extra GPU memory
            loss.lin_sim = getattr(self, buf_name)
        else:
            raise ValueError(f"No lin_sim buffer for ontology '{ontology}'")
        return loss


# ════════════════════════════════════════════════════════════════
#  Loader helper
# ════════════════════════════════════════════════════════════════

def load_preprocessing_artifacts(preproc_dir: str):
    """
    Load all precomputed artifacts from preprocess_v15.py output.

    Returns a dict with all arrays needed to instantiate v15 losses.
    """
    import json
    d = Path(preproc_dir) if not isinstance(preproc_dir, Path) else preproc_dir

    def load_npy(name):
        p = d / name
        if p.exists():
            return np.load(str(p))
        return None

    def load_json(name):
        p = d / name
        if p.exists():
            with open(p) as f:
                return json.load(f)
        return None

    artifacts = {
        'ic_mf':             load_npy('ic_mf.npy'),
        'ic_bp':             load_npy('ic_bp.npy'),
        'ic_cc':             load_npy('ic_cc.npy'),
        'lin_sim_mf':        load_npy('lin_sim_mf.npy'),
        'lin_sim_bp':        load_npy('lin_sim_bp.npy'),
        'lin_sim_cc':        load_npy('lin_sim_cc.npy'),
        'broad_cc_indices':  load_npy('broad_cc_indices.npy'),
        'broad_cc_map':      load_npy('broad_cc_map.npy'),
        'cobc_rules':        load_json('cobc_rules.json'),
        'vocabulary':        load_json('vocabulary.json'),
    }

    # Report what was found
    for k, v in artifacts.items():
        status = 'OK' if v is not None else 'MISSING'
        if isinstance(v, np.ndarray):
            print(f"  [{status}] {k}: {v.shape}")
        elif v is not None:
            print(f"  [{status}] {k}: loaded")
        else:
            print(f"  [{status}] {k}")

    return artifacts


# Expose Path for use in load_preprocessing_artifacts
from pathlib import Path
