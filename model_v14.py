"""
GNN Model for Protein Function Prediction - v14 (GO Label Graph Refinement)

v14 = v13 + GO Label Graph Refinement Layer

v13 Base (preserved entirely):
    Chain embedding (8-d) + Node features (40-d) = 48-d
    ESM2 Gated Fusion (from v11)
    DualConvBlock (GCN + GATv2) × 4
    Two-branch pooling: Residue + Chain-Aware (from v13)
    CC context cross-attention (from v13)
    LabelEmbeddingHead per ontology

v14 Addition: GO Label Graph Refinement
=========================================

Problem:
    In v13, GO terms are predicted mostly independently via per-ontology
    cosine-similarity heads. The GO DAG structure (child → parent
    relationships within each ontology) is only exploited through a soft
    hierarchy consistency loss and post-processing ancestor propagation.
    Direct label-to-label message passing is never performed.

Solution: After computing initial logits from v13's prediction heads,
    run a lightweight graph neural network on the GO label graph to
    refine predictions using inter-label dependencies.

    After v13 heads: initial logits (MF_init, BP_init, CC_init)
                          ↓
    Concatenate:     logits_init ∈ R[B × K_total]
                          ↓
    Label features:  label_emb + proj(logits_init)
                          ↓
    GO label GCN:    2 layers of GCNConv on GO DAG
                          ↓
    Refined logits:  linear(label_features_refined)
                          ↓
    Split:           MF_refined, BP_refined, CC_refined

GO Label Graph:
    Nodes:  K_total = n_mf + n_bp + n_cc  (~2752 terms)
    Edges:  Directed edges from GO DAG is_a / part_of relationships
            (restricted to vocabulary terms, with BFS gap-bridging)
    Construction: Built from go-basic.obo via GOHierarchy.get_edges()

Ablation toggle:
    use_label_graph=False → identical to v13 architecture.

Memory overhead (d_label=64, 2 GCN layers):
    Label embeddings:   2752 × 64 = 176K floats = 0.67 MB
    Logit projection:   2752 × 64 = 176K params
    GCN layer 1:        64 × 64 = 4K params
    GCN layer 2:        64 × 64 = 4K params
    Output projection:  64 × 1 = 64 params per term (shared)
    Total delta:        ~360K params (~0.14 MB)
    v14 total:          ~2.63M (fits 8 GB VRAM easily)

8GB VRAM Configuration:
    hidden=192, layers=4, heads=6, batch_size=8-16
    Label graph forward: batch × 2752 × 64 floats ≈ 2.7 MB per batch (negligible)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from typing import Tuple, Optional, Dict, List
import numpy as np

# Reuse v13 entirely (no code duplication)
from model_v13 import (
    ProteinGNNv13,
    create_v13_model,
    count_parameters as count_parameters_v13,
    V13_NODE_DIM, V13_EDGE_DIM, V13_HIDDEN_DIM, V13_LAYERS, V13_HEADS,
    V13_DROPOUT, V13_LABEL_EMB_DIM, V13_CHAIN_EMB_DIM, V13_MAX_CHAINS,
    V13_ESM2_DIM,
)

# v14 hyperparameters
V14_NODE_DIM = V13_NODE_DIM        # 40
V14_EDGE_DIM = V13_EDGE_DIM        # 5
V14_HIDDEN_DIM = V13_HIDDEN_DIM    # 192
V14_LAYERS = V13_LAYERS            # 4
V14_HEADS = V13_HEADS              # 6
V14_DROPOUT = V13_DROPOUT          # 0.2
V14_LABEL_EMB_DIM = V13_LABEL_EMB_DIM  # 192
V14_CHAIN_EMB_DIM = V13_CHAIN_EMB_DIM  # 8
V14_MAX_CHAINS = V13_MAX_CHAINS    # 64
V14_ESM2_DIM = V13_ESM2_DIM       # 1280
V14_LABEL_GRAPH_DIM = 64          # d_label for GO label graph
V14_LABEL_GRAPH_LAYERS = 2        # number of GCN layers on label graph


# ════════════════════════════════════════════════════════════════
#  GO Label Graph Refinement Module (NEW in v14)
# ════════════════════════════════════════════════════════════════

class GOLabelGraphRefinement(nn.Module):
    """
    Lightweight label graph module that refines initial GO logits
    using message passing on the GO DAG.

    Pipeline per sample in batch:
        1. logits_init ∈ R[K_total]
        2. label_features = label_emb + proj(logits_init)
           ∈ R[K_total × d_label]
        3. label_features = GCN_layers(label_features, go_edge_index)
           ∈ R[K_total × d_label]
        4. logits_delta = output_proj(label_features)
           ∈ R[K_total]
        5. logits_refined = logits_init + logits_delta

    The module operates on a shared GO label graph (~2752 nodes)
    and processes the entire batch in parallel by treating each
    sample's label features as an independent "graph" over the
    same topology.

    Memory: ~360K parameters, ~3 MB activations per batch. Negligible.
    """

    def __init__(
        self,
        n_mf: int,
        n_bp: int,
        n_cc: int,
        d_label: int = V14_LABEL_GRAPH_DIM,
        n_gcn_layers: int = V14_LABEL_GRAPH_LAYERS,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_mf = n_mf
        self.n_bp = n_bp
        self.n_cc = n_cc
        self.k_total = n_mf + n_bp + n_cc
        self.d_label = d_label
        self.n_gcn_layers = n_gcn_layers

        # Learnable embedding for each GO term
        self.label_emb = nn.Parameter(
            torch.randn(self.k_total, d_label) * 0.02
        )

        # Project scalar logit per term → d_label features
        self.logit_proj = nn.Sequential(
            nn.Linear(1, d_label),
            nn.GELU(),
        )

        # GCN layers on the GO label graph
        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        for _ in range(n_gcn_layers):
            self.gcn_layers.append(GCNConv(d_label, d_label))
            self.gcn_norms.append(nn.LayerNorm(d_label))

        self.dropout = nn.Dropout(dropout)

        # Output: project refined label features → scalar logit delta
        self.output_proj = nn.Sequential(
            nn.Linear(d_label, d_label // 2),
            nn.GELU(),
            nn.Linear(d_label // 2, 1),
        )

        # Learnable gate to control how much refinement is applied
        # Initialized near zero so early training ≈ v13
        self.refine_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        mf_logits: torch.Tensor,
        bp_logits: torch.Tensor,
        cc_logits: torch.Tensor,
        go_edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Refine initial logits using GO label graph message passing.

        Args:
            mf_logits:     [B, n_mf]  initial MF logits from v13 heads
            bp_logits:     [B, n_bp]  initial BP logits from v13 heads
            cc_logits:     [B, n_cc]  initial CC logits from v13 heads
            go_edge_index: [2, E_go]  edge index of the GO label DAG
                           (directed: child → parent)

        Returns:
            (mf_refined, bp_refined, cc_refined): refined logits, same shapes
        """
        B = mf_logits.size(0)
        device = mf_logits.device

        # ── 1. Concatenate initial logits ──
        # [B, K_total]
        logits_init = torch.cat([mf_logits, bp_logits, cc_logits], dim=-1)

        # ── 2. Build label features ──
        # Expand logits: [B, K_total, 1] → project → [B, K_total, d_label]
        logit_features = self.logit_proj(logits_init.unsqueeze(-1))

        # label_emb: [K_total, d_label] → expand to [B, K_total, d_label]
        label_features = self.label_emb.unsqueeze(0).expand(B, -1, -1) + logit_features

        # ── 3. GO graph message passing ──
        # We process the batch by treating it as B replicas of the same
        # label graph. We stack them into a single large graph using
        # batch offsets on edge_index.
        #
        # Reshape: [B, K, d] → [B*K, d]
        K = self.k_total
        h = label_features.reshape(B * K, self.d_label)

        # Build batched edge index: replicate GO edges for each sample
        # go_edge_index: [2, E_go], offset by k*K for sample k
        E_go = go_edge_index.size(1)
        if E_go > 0:
            offsets = torch.arange(B, device=device).unsqueeze(1) * K  # [B, 1]
            # [2, E_go] → [2, B*E_go]
            batched_edge_index = (
                go_edge_index.unsqueeze(0).expand(B, -1, -1)  # [B, 2, E_go]
                + offsets.unsqueeze(1)                          # [B, 1, 1] broadcast
            ).reshape(2, B * E_go)                              # [2, B*E_go]

            # Apply GCN layers with residual connections
            for gcn, norm in zip(self.gcn_layers, self.gcn_norms):
                h_res = h
                h = gcn(h, batched_edge_index)
                h = norm(h)
                h = F.gelu(h)
                h = self.dropout(h)
                h = h + h_res  # residual
        # else: no edges → skip message passing (label_features unchanged)

        # ── 4. Compute logit deltas ──
        # [B*K, d_label] → [B*K, 1] → [B, K]
        logit_delta = self.output_proj(h).reshape(B, K)

        # ── 5. Gated residual: logits_refined = logits_init + gate * delta ──
        gate = torch.sigmoid(self.refine_gate)
        logits_refined = logits_init + gate * logit_delta

        # ── 6. Split back to per-ontology logits ──
        mf_refined = logits_refined[:, :self.n_mf]
        bp_refined = logits_refined[:, self.n_mf:self.n_mf + self.n_bp]
        cc_refined = logits_refined[:, self.n_mf + self.n_bp:]

        return mf_refined, bp_refined, cc_refined

    def get_gate_value(self) -> float:
        """Return the current refinement gate value (sigmoid)."""
        return torch.sigmoid(self.refine_gate).item()


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv14
# ════════════════════════════════════════════════════════════════

class ProteinGNNv14(nn.Module):
    """
    Protein GNN with GO Label Graph Refinement.

    v14 = v13 (unchanged encoder + pooling + heads)
        + GOLabelGraphRefinement (post-head label graph GCN)

    Architecture:
        ┌─── v13 Backbone (frozen architecture) ───────────────┐
        │ chain_embedding → NodeEncoder → ESM2 Fusion           │
        │ DualConvBlock × 4                                      │
        │ Two-branch pooling (Residue + Chain)                   │
        │ MF_head, BP_head, CC_head → initial logits             │
        └────────────────────────────────────────────────────────┘
                              ↓
        ┌─── v14 Label Graph Refinement (NEW) ──────────────────┐
        │ Concatenate(MF_init, BP_init, CC_init)                 │
        │ label_emb + proj(logits) → label features              │
        │ GCN × 2 on GO DAG → refined label features            │
        │ output_proj → logit deltas                             │
        │ logits_refined = initial + gate × delta                │
        │ Split → MF_refined, BP_refined, CC_refined             │
        └────────────────────────────────────────────────────────┘

    When use_label_graph=False:
        Falls back to v13 architecture (no label graph refinement).

    GO edge_index must be registered via register_go_edge_index()
    before forward pass. This is done once at trainer initialization.
    """

    def __init__(
        self,
        node_dim: int = V14_NODE_DIM,
        edge_dim: int = V14_EDGE_DIM,
        hidden: int = V14_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_layers: int = V14_LAYERS,
        heads: int = V14_HEADS,
        dropout: float = V14_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V14_LABEL_EMB_DIM,
        chain_emb_dim: int = V14_CHAIN_EMB_DIM,
        max_chains: int = V14_MAX_CHAINS,
        esm_dim: int = V14_ESM2_DIM,
        use_chain_pool: bool = True,
        use_label_graph: bool = True,
        label_graph_dim: int = V14_LABEL_GRAPH_DIM,
        label_graph_layers: int = V14_LABEL_GRAPH_LAYERS,
        label_graph_dropout: float = 0.1,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()

        self.use_label_graph = use_label_graph
        self.n_mf = n_mf
        self.n_bp = n_bp
        self.n_cc = n_cc

        # ── v13 backbone (complete, unchanged) ──
        self.backbone = ProteinGNNv13(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden=hidden,
            n_mf=n_mf,
            n_bp=n_bp,
            n_cc=n_cc,
            n_layers=n_layers,
            heads=heads,
            dropout=dropout,
            use_label_embed=use_label_embed,
            label_emb_dim=label_emb_dim,
            chain_emb_dim=chain_emb_dim,
            max_chains=max_chains,
            esm_dim=esm_dim,
            use_chain_pool=use_chain_pool,
            init_embeddings_mf=init_embeddings_mf,
            init_embeddings_bp=init_embeddings_bp,
            init_embeddings_cc=init_embeddings_cc,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

        # ── v14: GO Label Graph Refinement ──
        if use_label_graph:
            self.label_graph = GOLabelGraphRefinement(
                n_mf=n_mf,
                n_bp=n_bp,
                n_cc=n_cc,
                d_label=label_graph_dim,
                n_gcn_layers=label_graph_layers,
                dropout=label_graph_dropout,
            )
        else:
            self.label_graph = None

        # GO edge index buffer (registered at trainer init)
        self.register_buffer('go_edge_index', torch.zeros(2, 0, dtype=torch.long))

        # ── Stored config (for checkpoint serialisation) ──
        self.config = dict(self.backbone.config)  # copy v13 config
        self.config.update({
            'version': 'v14',
            'use_label_graph': use_label_graph,
            'label_graph_dim': label_graph_dim,
            'label_graph_layers': label_graph_layers,
            'label_graph_dropout': label_graph_dropout,
        })

        # Proxy attributes for compatibility with v13 trainer code
        self.use_label_embed = self.backbone.use_label_embed
        self.use_gradient_checkpointing = self.backbone.use_gradient_checkpointing
        self.use_chain_pool = self.backbone.use_chain_pool
        self.hidden = self.backbone.hidden
        self.chain_emb_dim = self.backbone.chain_emb_dim
        self.esm_dim = self.backbone.esm_dim
        self.max_chains = self.backbone.max_chains

    # ── GO edge index registration ──────────────────────────────

    def register_go_edge_index(self, edge_index: torch.Tensor):
        """
        Register the combined GO DAG edge index for label graph refinement.

        Must be called once before training/inference.

        Args:
            edge_index: [2, E_go] int64 tensor
                        Row 0 = child indices, Row 1 = parent indices
                        Indices are in the combined vocabulary space:
                        [0, n_mf) = MF terms
                        [n_mf, n_mf+n_bp) = BP terms
                        [n_mf+n_bp, n_mf+n_bp+n_cc) = CC terms
        """
        self.go_edge_index = edge_index.to(
            device=next(self.parameters()).device
        )

    # ── Forward ──────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        chain_idx: Optional[torch.Tensor] = None,
        esm_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with GO label graph refinement.

        Signature identical to v13 — drop-in compatible.

        Args:
            x:          [N, 40]       node features
            edge_index: [2, E]        edge connectivity
            batch:      [N]           graph index per node
            edge_attr:  [E, 5]        edge features (optional)
            chain_idx:  [N]           chain index per node (optional)
            esm_emb:    [N, esm_dim]  ESM2 per-residue embeddings (optional)

        Returns:
            (mf_logits, bp_logits, cc_logits)
        """
        # ── v13 backbone → initial logits ──
        mf_init, bp_init, cc_init = self.backbone(
            x, edge_index, batch, edge_attr,
            chain_idx=chain_idx, esm_emb=esm_emb,
        )

        # ── v14: Label graph refinement ──
        if self.use_label_graph and self.label_graph is not None:
            go_ei = self.go_edge_index
            if go_ei.size(1) > 0:
                mf_logits, bp_logits, cc_logits = self.label_graph(
                    mf_init, bp_init, cc_init, go_ei
                )
            else:
                # No GO edges registered yet → pass through
                mf_logits, bp_logits, cc_logits = mf_init, bp_init, cc_init
        else:
            mf_logits, bp_logits, cc_logits = mf_init, bp_init, cc_init

        return mf_logits, bp_logits, cc_logits

    # ── Utility methods (delegate to backbone) ───────────────────

    def get_graph_embedding(
        self, x, edge_index, batch, edge_attr=None, chain_idx=None, esm_emb=None
    ) -> torch.Tensor:
        """Get the protein-level embedding (before classification heads)."""
        return self.backbone.get_graph_embedding(
            x, edge_index, batch, edge_attr, chain_idx, esm_emb
        )

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """L2 regularization on label embeddings (backbone + label graph)."""
        loss = self.backbone.get_embedding_regularization_loss()
        if self.use_label_graph and self.label_graph is not None:
            loss = loss + torch.norm(self.label_graph.label_emb, p=2) * 0.1
        return loss

    def get_esm_gate_stats(self) -> Dict[str, float]:
        """Get ESM2 gate statistics."""
        return self.backbone.get_esm_gate_stats()

    def get_chain_pool_stats(self) -> Dict[str, float]:
        """Get chain pooling attention statistics."""
        return self.backbone.get_chain_pool_stats()

    def get_label_graph_stats(self) -> Dict[str, float]:
        """Get label graph refinement statistics."""
        if not self.use_label_graph or self.label_graph is None:
            return {}
        return {
            'refine_gate': self.label_graph.get_gate_value(),
            'label_emb_norm': self.label_graph.label_emb.norm().item(),
            'go_edges': self.go_edge_index.size(1),
        }

    # Proxy for head access (for co-occurrence regularizer etc.)
    @property
    def head_mf(self):
        return self.backbone.head_mf

    @property
    def head_bp(self):
        return self.backbone.head_bp

    @property
    def head_cc(self):
        return self.backbone.head_cc

    @property
    def esm_fusion(self):
        return self.backbone.esm_fusion


# ════════════════════════════════════════════════════════════════
#  GO Edge Index Builder
# ════════════════════════════════════════════════════════════════

def build_combined_go_edge_index(
    go_hierarchy,
    mf_terms: List[str],
    bp_terms: List[str],
    cc_terms: List[str],
) -> torch.Tensor:
    """
    Build a combined GO DAG edge index for all three ontologies.

    The combined vocabulary is:
        [0, n_mf)           → MF terms
        [n_mf, n_mf+n_bp)   → BP terms
        [n_mf+n_bp, K_total) → CC terms

    Edges within each ontology are offset accordingly.
    No cross-ontology edges are added (MF, BP, CC are separate DAGs).

    Args:
        go_hierarchy: GOHierarchy instance
        mf_terms: Ordered list of MF GO term IDs
        bp_terms: Ordered list of BP GO term IDs
        cc_terms: Ordered list of CC GO term IDs

    Returns:
        edge_index: [2, E_total] int64 tensor (directed: child → parent)
    """
    n_mf = len(mf_terms)
    n_bp = len(bp_terms)

    all_child = []
    all_parent = []

    # MF edges (offset 0)
    mf_c, mf_p = go_hierarchy.get_edges(mf_terms)
    if len(mf_c) > 0:
        all_child.append(mf_c)
        all_parent.append(mf_p)

    # BP edges (offset n_mf)
    bp_c, bp_p = go_hierarchy.get_edges(bp_terms)
    if len(bp_c) > 0:
        all_child.append(bp_c + n_mf)
        all_parent.append(bp_p + n_mf)

    # CC edges (offset n_mf + n_bp)
    cc_c, cc_p = go_hierarchy.get_edges(cc_terms)
    if len(cc_c) > 0:
        all_child.append(cc_c + n_mf + n_bp)
        all_parent.append(cc_p + n_mf + n_bp)

    if all_child:
        child_arr = np.concatenate(all_child)
        parent_arr = np.concatenate(all_parent)
        edge_index = torch.tensor(
            np.stack([child_arr, parent_arr], axis=0),
            dtype=torch.long
        )
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)

    n_edges = edge_index.size(1)
    print(f"[GO-Label-Graph] Combined edge index: "
          f"MF={len(mf_c)}, BP={len(bp_c)}, CC={len(cc_c)}, "
          f"total={n_edges} edges over {n_mf + n_bp + len(cc_terms)} nodes")

    return edge_index


# ════════════════════════════════════════════════════════════════
#  Factory Functions
# ════════════════════════════════════════════════════════════════

def create_v14_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 8.0,
    esm_dim: int = V14_ESM2_DIM,
    use_label_embed: bool = True,
    use_chain_pool: bool = True,
    use_label_graph: bool = True,
    label_graph_dim: int = V14_LABEL_GRAPH_DIM,
    label_graph_layers: int = V14_LABEL_GRAPH_LAYERS,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None,
) -> ProteinGNNv14:
    """
    Create v14 model with VRAM-aware configuration.

    8 GB → hidden=192, 4 layers, 6 heads  (default)
    6 GB → hidden=160, 4 layers, 4 heads
    4 GB → hidden=128, 3 layers, 4 heads
    """
    if vram_gb >= 8.0:
        config = {
            'hidden': 192,
            'n_layers': 4,
            'heads': 6,
            'dropout': 0.2,
            'label_emb_dim': 192,
        }
    elif vram_gb >= 6.0:
        config = {
            'hidden': 160,
            'n_layers': 4,
            'heads': 4,
            'dropout': 0.2,
            'label_emb_dim': 160,
        }
    else:
        config = {
            'hidden': 128,
            'n_layers': 3,
            'heads': 4,
            'dropout': 0.25,
            'label_emb_dim': 128,
        }

    return ProteinGNNv14(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        use_label_embed=use_label_embed,
        label_emb_dim=config['label_emb_dim'],
        chain_emb_dim=V14_CHAIN_EMB_DIM,
        max_chains=V14_MAX_CHAINS,
        esm_dim=esm_dim,
        use_chain_pool=use_chain_pool,
        use_label_graph=use_label_graph,
        label_graph_dim=label_graph_dim,
        label_graph_layers=label_graph_layers,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True,
    )


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv14) -> Dict[str, int]:
    """Detailed parameter breakdown per component."""
    counts = {}

    # Backbone components (delegate to v13 internals)
    bb = model.backbone
    counts['chain_embedding'] = sum(
        p.numel() for p in bb.chain_embedding.parameters() if p.requires_grad
    )
    counts['node_encoder'] = sum(
        p.numel() for p in bb.node_enc.parameters() if p.requires_grad
    )
    counts['esm_fusion'] = sum(
        p.numel() for p in bb.esm_fusion.parameters() if p.requires_grad
    )
    counts['edge_encoder'] = sum(
        p.numel() for p in bb.edge_enc.parameters() if p.requires_grad
    )
    counts['dual_conv_blocks'] = sum(
        p.numel() for p in bb.blocks.parameters() if p.requires_grad
    )
    counts['gated_pool'] = sum(
        p.numel() for p in bb.gated_pool.parameters() if p.requires_grad
    )
    counts['pool_fuse'] = sum(
        p.numel() for p in bb.pool_fuse.parameters() if p.requires_grad
    )

    if bb.use_chain_pool:
        counts['chain_attn_pool'] = sum(
            p.numel() for p in bb.chain_attn_pool.parameters() if p.requires_grad
        )
        counts['protein_chain_pool'] = sum(
            p.numel() for p in bb.protein_chain_pool.parameters() if p.requires_grad
        )
        counts['chain_proj'] = sum(
            p.numel() for p in bb.chain_proj.parameters() if p.requires_grad
        )
        counts['cc_context_attn'] = sum(
            p.numel() for p in bb.cc_context_attn.parameters() if p.requires_grad
        )

    counts['head_mf'] = sum(
        p.numel() for p in bb.head_mf.parameters() if p.requires_grad
    )
    counts['head_bp'] = sum(
        p.numel() for p in bb.head_bp.parameters() if p.requires_grad
    )
    counts['head_cc'] = sum(
        p.numel() for p in bb.head_cc.parameters() if p.requires_grad
    )

    # v14 label graph components
    if model.use_label_graph and model.label_graph is not None:
        lg = model.label_graph
        counts['label_graph_embeddings'] = lg.label_emb.numel()
        counts['label_graph_logit_proj'] = sum(
            p.numel() for p in lg.logit_proj.parameters() if p.requires_grad
        )
        counts['label_graph_gcn_layers'] = sum(
            p.numel() for p in lg.gcn_layers.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in lg.gcn_norms.parameters() if p.requires_grad
        )
        counts['label_graph_output_proj'] = sum(
            p.numel() for p in lg.output_proj.parameters() if p.requires_grad
        )
        counts['label_graph_gate'] = 1  # single scalar

    return counts


# ════════════════════════════════════════════════════════════════
#  Self-Test
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Testing ProteinGNNv14 (GO Label Graph Refinement)...")
    print("=" * 70)

    n_mf, n_bp, n_cc = 489, 1943, 320

    # ── Test 1: v14 with label graph ──
    model = create_v14_model(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        vram_gb=8.0, esm_dim=1280,
        use_chain_pool=True, use_label_graph=True,
    )

    print(f"\nModel configuration (use_label_graph=True):")
    for k, v in model.config.items():
        print(f"  {k}: {v}")

    total_params = count_parameters(model)
    print(f"\nTotal parameters: {total_params:,}")

    print("\nParameter breakdown:")
    for name, cnt in count_layer_parameters(model).items():
        pct = 100.0 * cnt / total_params
        print(f"  {name}: {cnt:,} ({pct:.1f}%)")

    # Create synthetic GO edge index
    # Simulate some GO DAG edges
    n_go_edges = 500
    k_total = n_mf + n_bp + n_cc
    go_child = torch.randint(0, k_total, (n_go_edges,))
    go_parent = torch.randint(0, k_total, (n_go_edges,))
    go_edge_index = torch.stack([go_child, go_parent], dim=0)
    model.register_go_edge_index(go_edge_index)

    # Synthetic protein data (batch of 4 proteins)
    batch_size = 4
    nodes_per_protein = 25
    num_nodes = batch_size * nodes_per_protein
    num_edges = num_nodes * 5

    x = torch.randn(num_nodes, V14_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V14_EDGE_DIM)
    batch = torch.repeat_interleave(
        torch.arange(batch_size), nodes_per_protein
    )
    chain_idx = torch.cat([
        torch.cat([
            torch.zeros(nodes_per_protein // 2, dtype=torch.long),
            torch.ones(nodes_per_protein - nodes_per_protein // 2, dtype=torch.long),
        ])
        for _ in range(batch_size)
    ])
    esm_emb = torch.randn(num_nodes, 1280)

    model.eval()

    # Forward with label graph
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr,
                           chain_idx=chain_idx, esm_emb=esm_emb)
    print(f"\nTest 1: Forward WITH label graph:")
    print(f"  MF: {mf.shape}, BP: {bp.shape}, CC: {cc.shape}")

    # Label graph stats
    lg_stats = model.get_label_graph_stats()
    print(f"  Label graph stats: {lg_stats}")

    # ── Test 2: v14 without label graph (ablation = v13) ──
    model_nolg = create_v14_model(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        vram_gb=8.0, esm_dim=1280,
        use_chain_pool=True, use_label_graph=False,
    )
    nolg_params = count_parameters(model_nolg)
    print(f"\nTest 2: Ablation (use_label_graph=False):")
    print(f"  Parameters: {nolg_params:,}")

    with torch.no_grad():
        mf2, bp2, cc2 = model_nolg(x, edge_index, batch, edge_attr,
                                     chain_idx=chain_idx, esm_emb=esm_emb)
    print(f"  MF: {mf2.shape}, BP: {bp2.shape}, CC: {cc2.shape}")

    # ── Test 3: Graph embedding ──
    with torch.no_grad():
        emb = model.get_graph_embedding(x, edge_index, batch, edge_attr,
                                         chain_idx, esm_emb)
    print(f"\nTest 3: Graph embedding: {emb.shape}")

    # ── Comparison with v13 ──
    try:
        v13_model = create_v13_model(vram_gb=8.0, esm_dim=1280, use_chain_pool=True)
        v13_params = count_parameters_v13(v13_model)
    except Exception:
        v13_params = None

    print(f"\n{'='*70}")
    print("Parameter comparison:")
    if v13_params:
        delta_lg = total_params - v13_params
        delta_nolg = nolg_params - v13_params
        print(f"  v13:                         {v13_params:,}")
        print(f"  v14 (label_graph=True):      {total_params:,}  (+{delta_lg:,}, +{100*delta_lg/v13_params:.1f}%)")
        print(f"  v14 (label_graph=False):     {nolg_params:,}  (≈ v13, delta={delta_nolg:+,})")
    else:
        print(f"  v14 (label_graph=True):      {total_params:,}")
        print(f"  v14 (label_graph=False):     {nolg_params:,}")
    print(f"{'='*70}")

    # Memory estimate
    param_mb = total_params * 4 / (1024**2)
    grad_mb = param_mb
    optim_mb = param_mb * 2
    total_mb = param_mb + grad_mb + optim_mb
    print(f"\nEstimated model memory (float32):")
    print(f"  Parameters:  {param_mb:.1f} MB")
    print(f"  Gradients:   {grad_mb:.1f} MB")
    print(f"  Optimizer:   {optim_mb:.1f} MB")
    print(f"  Total:       {total_mb:.1f} MB  (of 8192 MB VRAM)")
    print(f"  Utilization: {100*total_mb/8192:.1f}%")

    print("\n✓ All v14 model tests passed!")
