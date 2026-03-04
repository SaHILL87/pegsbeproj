"""
model_v13.py — HPUGO Loss Wrapper over GOBoost's Multi-Grained Focal Loss

This module adds three HPUGO components on top of GOBoost's proven MGFL:
  1. DAG Hierarchy Constraint  — parent ≥ child probability enforcement
  2. PU-Aware Negative Reweighting — downweight likely false-negatives
  3. Adaptive Long-Tail Boosting — EMA difficulty-based per-term weights

Each component can be ablated via flags. The GOBoost model and data
pipeline remain completely unchanged.
"""

import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Tuple

import obonet
import networkx as nx


# ═══════════════════════════════════════════════════════════════
#  1. GO Hierarchy Utilities
# ═══════════════════════════════════════════════════════════════

def load_go_hierarchy(obo_path: str, goterms: list, ontology: str):
    """
    Parse go-basic.obo and extract parent→child edges among the given goterms.
    
    Returns:
        edges: Tensor of shape [2, E] where edges[0] = child indices,
               edges[1] = parent indices. A parent's probability should be
               >= its child's probability.
    """
    go_graph = obonet.read_obo(open(obo_path, 'r'))
    go2id = {go: i for i, go in enumerate(goterms)}
    
    child_ids, parent_ids = [], []
    for goterm in goterms:
        if goterm not in go_graph:
            continue
        # In the GO DAG, ancestors = nx.descendants (obonet uses reversed edges)
        parents = set(goterms).intersection(nx.descendants(go_graph, goterm))
        for parent in parents:
            if parent in go2id:
                child_ids.append(go2id[goterm])
                parent_ids.append(go2id[parent])
    
    if len(child_ids) == 0:
        return None
    
    edges = torch.tensor([child_ids, parent_ids], dtype=torch.long)
    return edges


# ═══════════════════════════════════════════════════════════════
#  2. DAG Hierarchy Constraint
# ═══════════════════════════════════════════════════════════════

class HierarchyConstraint(nn.Module):
    """
    Enforce parent ≥ child in probability space.
    L_hier = mean(max(0, P_child - P_parent))
    """

    def __init__(self, edges: Optional[torch.Tensor] = None):
        super().__init__()
        if edges is not None:
            self.register_buffer('child_idx', edges[0])
            self.register_buffer('parent_idx', edges[1])
            self.has_edges = True
        else:
            self.has_edges = False

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            probs: [B, K] sigmoid probabilities
        Returns:
            scalar penalty
        """
        if not self.has_edges:
            return torch.tensor(0.0, device=probs.device)
        
        p_child = probs[:, self.child_idx]    # [B, E]
        p_parent = probs[:, self.parent_idx]  # [B, E]
        violations = F.relu(p_child - p_parent)  # [B, E]
        return violations.mean()


# ═══════════════════════════════════════════════════════════════
#  3. PU-Aware Negative Reweighting
# ═══════════════════════════════════════════════════════════════

class PUReweighter(nn.Module):
    """
    Instead of full nnPU (which was unstable), simply reweight the
    negative term in the loss. For each GO term t with class prior π_t:
      - Positive weight: 1.0  (observed positives are reliable)
      - Negative weight: (1 - π_t)  (some negatives are actually positives)
    
    This is a soft version that works with any base loss.
    """

    def __init__(self, prior: Optional[torch.Tensor] = None):
        super().__init__()
        if prior is not None:
            # neg_weight = 1 - prior, clamped to [0.5, 1.0]
            neg_weight = (1.0 - prior.float()).clamp(0.5, 1.0)
            self.register_buffer('neg_weight', neg_weight)
        else:
            self.neg_weight = None

    def get_sample_weight(self, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            labels: [B, K] binary labels (1=positive, 0=unlabeled)
        Returns:
            weights: [B, K] per-sample-per-term weights
        """
        if self.neg_weight is None:
            return torch.ones_like(labels)
        
        K = labels.shape[1]
        w = self.neg_weight[:K]  # handle size mismatch
        # positives: weight=1, negatives: weight=(1-prior)
        weights = labels + (1.0 - labels) * w.unsqueeze(0)
        return weights


# ═══════════════════════════════════════════════════════════════
#  4. Adaptive Long-Tail Boosting
# ═══════════════════════════════════════════════════════════════

class AdaptiveBooster(nn.Module):
    """
    EMA-based per-term difficulty weighting.
    Hard (high-loss) terms get boosted, easy terms get dampened.
    """

    def __init__(self, n_terms: int, ema_alpha: float = 0.1):
        super().__init__()
        self.register_buffer('difficulty', torch.ones(n_terms))
        self.ema_alpha = ema_alpha
        self._initialized = False

    @torch.no_grad()
    def update(self, per_term_loss: torch.Tensor):
        """Update difficulty scores with EMA."""
        K = per_term_loss.shape[0]
        if not self._initialized:
            self.difficulty[:K] = per_term_loss.detach()
            self._initialized = True
        else:
            alpha = self.ema_alpha
            self.difficulty[:K] = (
                (1 - alpha) * self.difficulty[:K] + alpha * per_term_loss.detach()
            )

    def get_weights(self) -> torch.Tensor:
        """
        Returns per-term weights. Higher difficulty → higher weight.
        Normalized so mean weight = 1.0.
        """
        w = self.difficulty / (self.difficulty.mean() + 1e-7)
        return w.clamp(0.5, 3.0)  # prevent extreme weights


# ═══════════════════════════════════════════════════════════════
#  5. HPUGO Loss V13 (Main Loss Module)
# ═══════════════════════════════════════════════════════════════

class HPUGOLossV13(nn.Module):
    """
    GOBoost's Multi-Grained Focal Loss + HPUGO enhancements.
    
    Components:
      1. MGFL base (asymmetric focal loss with distribution weights)
      2. + DAG hierarchy constraint (optional)
      3. + PU-aware negative reweighting (optional)
      4. + Adaptive long-tail boosting (optional)
    
    Ablation flags:
      use_hierarchy, use_pu_reweight, use_adaptive
    """

    def __init__(
        self,
        n_terms: int,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        mgfl_pow: int = 6,
        hierarchy_lambda: float = 0.1,
        hierarchy_edges: Optional[torch.Tensor] = None,
        prior: Optional[torch.Tensor] = None,
        use_hierarchy: bool = True,
        use_pu_reweight: bool = True,
        use_adaptive: bool = True,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.mgfl_pow = mgfl_pow
        self.hierarchy_lambda = hierarchy_lambda
        
        # Ablation flags
        self.use_hierarchy = use_hierarchy
        self.use_pu_reweight = use_pu_reweight
        self.use_adaptive = use_adaptive

        # MGFL distribution weights (initialized later via create_weight)
        self.register_buffer('mgfl_weight', torch.ones(n_terms))
        
        # HPUGO components
        self.hierarchy = HierarchyConstraint(
            hierarchy_edges if use_hierarchy else None
        )
        self.pu_reweighter = PUReweighter(prior if use_pu_reweight else None)
        self.adaptive_booster = AdaptiveBooster(
            n_terms
        ) if use_adaptive else None

    def create_weight(self, distribution_path: str):
        """Load GOBoost-style distribution weights from file."""
        with open(distribution_path) as f:
            for line in f:
                list_temp = line.replace(" ", "").split(",")
        list_distribution = list(map(int, list_temp))
        num = sum(list_distribution)
        prob = [i / num for i in list_distribution]
        prob = torch.FloatTensor(prob)
        max_prob = prob.max().item()
        prob = prob / max_prob
        weight = pow(- prob.log() + 1, 1 / self.mgfl_pow)
        self.mgfl_weight = weight.to(self.mgfl_weight.device)

    def forward(
        self,
        out1: torch.Tensor,
        out2: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            out1: [B, K] logits from head 1 (graph pooling)
            out2: [B, K] logits from head 2 (ADD_GCN)
            y:    [B, K] binary labels
            
        Returns:
            (total_loss, stats_dict)
        """
        eps = 1e-8
        
        # Combined prediction (GOBoost-style)
        x_sigmoid = torch.sigmoid(0.5 * out1 + 0.5 * out2)
        
        # ─── Base MGFL ───
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid
        
        # Negative clipping (label smoothing for negatives)
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)
        
        # BCE components
        los_pos = y * torch.log(xs_pos.clamp(min=eps))         # [B, K]
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=eps))   # [B, K]
        loss = los_pos + los_neg                                # [B, K]
        
        # Distribution weighting
        K = loss.shape[1]
        mgfl_w = self.mgfl_weight[:K].to(loss.device)
        loss = loss * mgfl_w.unsqueeze(0)
        
        # ─── HPUGO: PU-aware negative reweighting ───
        if self.use_pu_reweight:
            pu_weights = self.pu_reweighter.get_sample_weight(y)  # [B, K]
            loss = loss * pu_weights
        
        # Asymmetric focal modulation
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            with torch.no_grad():
                pt0 = xs_pos * y
                pt1 = xs_neg * (1 - y)
                pt = pt0 + pt1
                one_sided_gamma = (
                    self.gamma_pos * y + 
                    (self.gamma_neg + mgfl_w.unsqueeze(0)) * (1 - y)
                )
                one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss = loss * one_sided_w
        
        # Per-term mean loss (for adaptive boosting)
        per_term_loss = (-loss).mean(dim=0)  # [K], positive values
        
        # ─── HPUGO: Adaptive long-tail boosting ───
        if self.use_adaptive and self.adaptive_booster is not None:
            self.adaptive_booster.update(per_term_loss)
            boost_weights = self.adaptive_booster.get_weights()[:K]
            loss = loss * boost_weights.unsqueeze(0)
        
        # Aggregate
        mgfl_loss = -loss.sum() / loss.shape[0]  # mean over batch, sum over terms
        
        # ─── HPUGO: DAG hierarchy constraint ───
        hier_loss = torch.tensor(0.0, device=out1.device)
        if self.use_hierarchy:
            probs = x_sigmoid.detach()  # don't backprop hierarchy through sigmoid
            # Actually, we need gradients for hierarchy
            probs_grad = torch.sigmoid(0.5 * out1 + 0.5 * out2)
            hier_loss = self.hierarchy(probs_grad)
        
        total_loss = mgfl_loss + self.hierarchy_lambda * hier_loss
        
        stats = {
            'mgfl_loss': mgfl_loss.item(),
            'hier_loss': hier_loss.item(),
            'total_loss': total_loss.item(),
        }
        if self.use_adaptive and self.adaptive_booster is not None:
            stats['boost_std'] = boost_weights.std().item()
        
        return total_loss, stats


# ═══════════════════════════════════════════════════════════════
#  6. Factory Function
# ═══════════════════════════════════════════════════════════════

def create_hpugo_loss_v13(
    n_terms: int,
    distribution_path: str,
    obo_path: str = "GOBoost/data/go-basic.obo",
    goterms: list = None,
    ontology: str = "bp",
    prior: Optional[torch.Tensor] = None,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
    mgfl_pow: int = 6,
    hierarchy_lambda: float = 0.1,
    use_hierarchy: bool = True,
    use_pu_reweight: bool = True,
    use_adaptive: bool = True,
) -> HPUGOLossV13:
    """
    Factory function to create the v13 HPUGO loss.
    
    Args:
        n_terms: number of GO terms for this ontology
        distribution_path: path to GOBoost distribution file
        obo_path: path to go-basic.obo
        goterms: list of GO term IDs 
        ontology: 'mf', 'bp', or 'cc'
        prior: [K] tensor of class priors (label frequencies)
        gamma_neg/gamma_pos: focal loss exponents
        clip: negative clipping value
        mgfl_pow: distribution weight power
        hierarchy_lambda: weight for hierarchy constraint
        use_hierarchy/use_pu_reweight/use_adaptive: ablation flags
    """
    # Load hierarchy edges
    hier_edges = None
    if use_hierarchy and goterms is not None:
        try:
            hier_edges = load_go_hierarchy(obo_path, goterms, ontology)
            if hier_edges is not None:
                print(f"  [HPUGO] {ontology.upper()}: {hier_edges.shape[1]} hierarchy edges")
            else:
                print(f"  [HPUGO] {ontology.upper()}: no hierarchy edges found")
        except Exception as e:
            print(f"  [HPUGO] Warning: could not load hierarchy: {e}")
    
    # Compute prior from distribution if not provided
    if prior is None and distribution_path:
        try:
            with open(distribution_path) as f:
                for line in f:
                    list_temp = line.replace(" ", "").split(",")
            counts = np.array(list(map(int, list_temp)), dtype=np.float32)
            total = counts.sum()
            prior = torch.from_numpy(counts / total)
        except Exception:
            prior = None
    
    loss_fn = HPUGOLossV13(
        n_terms=n_terms,
        gamma_neg=gamma_neg,
        gamma_pos=gamma_pos,
        clip=clip,
        mgfl_pow=mgfl_pow,
        hierarchy_lambda=hierarchy_lambda,
        hierarchy_edges=hier_edges,
        prior=prior,
        use_hierarchy=use_hierarchy,
        use_pu_reweight=use_pu_reweight,
        use_adaptive=use_adaptive,
    )
    
    # Load distribution weights
    if distribution_path:
        loss_fn.create_weight(distribution_path)
    
    return loss_fn


# ═══════════════════════════════════════════════════════════════
#  7. Self-Test
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("model_v13.py — Self-Test")
    print("=" * 60)
    
    B, K = 4, 50
    out1 = torch.randn(B, K)
    out2 = torch.randn(B, K)
    y = torch.randint(0, 2, (B, K)).float()
    
    # Test without hierarchy
    prior = torch.rand(K) * 0.1 + 0.01  # priors between 0.01 and 0.11
    loss_fn = HPUGOLossV13(
        n_terms=K,
        hierarchy_edges=None,
        prior=prior,
        use_hierarchy=False,
        use_pu_reweight=True,
        use_adaptive=True,
    )
    
    total_loss, stats = loss_fn(out1, out2, y)
    print(f"\nTest 1 (PU + Adaptive, no hierarchy):")
    print(f"  Loss: {total_loss.item():.4f}")
    print(f"  Stats: {stats}")
    assert total_loss.item() > 0, "Loss should be positive!"
    assert not torch.isnan(total_loss), "Loss should not be NaN!"
    
    # Test with dummy hierarchy edges
    edges = torch.tensor([[0, 1, 2], [5, 10, 15]], dtype=torch.long)
    loss_fn2 = HPUGOLossV13(
        n_terms=K,
        hierarchy_edges=edges,
        prior=prior,
        use_hierarchy=True,
        use_pu_reweight=True,
        use_adaptive=True,
    )
    
    total_loss2, stats2 = loss_fn2(out1, out2, y)
    print(f"\nTest 2 (Full HPUGO — PU + Hierarchy + Adaptive):")
    print(f"  Loss: {total_loss2.item():.4f}")
    print(f"  Stats: {stats2}")
    assert total_loss2.item() > 0, "Loss should be positive!"
    
    # Test ablation: all off (pure MGFL)
    loss_fn3 = HPUGOLossV13(
        n_terms=K,
        use_hierarchy=False,
        use_pu_reweight=False,
        use_adaptive=False,
    )
    total_loss3, stats3 = loss_fn3(out1, out2, y)
    print(f"\nTest 3 (Ablation — pure MGFL baseline):")
    print(f"  Loss: {total_loss3.item():.4f}")
    print(f"  Stats: {stats3}")
    
    # Gradient check
    out1.requires_grad_(True)
    out2.requires_grad_(True)
    loss, _ = loss_fn2(out1, out2, y)
    loss.backward()
    print(f"\nGradient check:")
    print(f"  out1.grad norm: {out1.grad.norm().item():.6f}")
    print(f"  out2.grad norm: {out2.grad.norm().item():.6f}")
    assert out1.grad is not None and out1.grad.norm() > 0, "Gradients should flow!"
    
    print(f"\n{'=' * 60}")
    print("All self-tests PASSED ✓")
    print(f"{'=' * 60}")
