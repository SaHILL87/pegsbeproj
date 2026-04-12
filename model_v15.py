"""
ProteinGNN v15 — Clean Model Architecture

Changes over v13:
  1. hidden=256 (up from 192)
  2. ChainGATv2: chain-level GATv2 on the within-protein chain graph
     (after ChainAttentionPool, before ProteinChainPool)
  3. MultiHeadCCContextAttention: 4-head cross-attention for CC context
     (replaces single-head CCContextAttention from v13)
  4. ChainBroadHead: linear chain→n_broad_cc for supervised chain-level CC
  5. Forward returns chain_cc_logits and chain_to_graph in addition to
     the standard (mf_logits, bp_logits, cc_logits)

Backward compatibility:
  Same node feature format as v10/v13 (40-d + 8-d chain emb).
  Same ESM2 gated fusion.
  Same DualConvBlock × 4 GNN backbone.
  Same triple residue pooling (Branch 1).
  use_chain_pool=False → identical to v11 (ablation mode).

Parameter count at hidden=256:
  ~3.8M total (vs 2.27M for v13 at hidden=192).
  Fits 8 GB VRAM comfortably with batch_size=12.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import (
    global_mean_pool, global_max_pool, global_add_pool, GATv2Conv
)
from torch_geometric.utils import softmax
from typing import Tuple, Optional, Dict
import numpy as np

# Reuse v13/v11 building blocks
from model_v13 import (
    ChainAttentionPool,
    ProteinChainPool,
)
from model_v11 import (
    V11_NODE_DIM, V11_EDGE_DIM, V11_CHAIN_EMB_DIM, V11_MAX_CHAINS, V11_ESM2_DIM,
    V11_DROPOUT,
    GatedAttentionPool,
    DualConvBlock,
    LabelEmbeddingHead,
    ESM2GatedFusion,
)

# ── v15 hyperparameters ──────────────────────────────────────────
V15_NODE_DIM     = V11_NODE_DIM        # 40
V15_EDGE_DIM     = V11_EDGE_DIM        # 5
V15_HIDDEN_DIM   = 256                 # increased from 192
V15_LAYERS       = 4
V15_HEADS        = 8                   # 256 / 8 = 32 per head
V15_DROPOUT      = V11_DROPOUT         # 0.2
V15_LABEL_EMB    = 256
V15_CHAIN_EMB    = V11_CHAIN_EMB_DIM   # 8
V15_MAX_CHAINS   = V11_MAX_CHAINS      # 64
V15_ESM2_DIM     = V11_ESM2_DIM        # 1280
V15_CHAIN_HEADS  = 4                   # GAT heads for chain-level graph
V15_CC_ATT_HEADS = 4                   # heads for CC cross-attention


# ════════════════════════════════════════════════════════════════
#  Chain-Level GATv2
# ════════════════════════════════════════════════════════════════

class ChainGATv2(nn.Module):
    """
    GATv2 operating on the chain-level graph within each protein.

    Nodes:    chain embeddings [N_chains, hidden] from ChainAttentionPool
    Edges:    fully-connected within each protein (built on-the-fly)
    Edge feat: 1-d normalized chain-order difference

    This lets chains exchange information about each other — capturing
    inter-chain dependencies critical for CC localization.

    For monomers (1 chain), the graph has no edges; GATv2 applies only
    the linear transformation (no aggregation). Safe and efficient.
    """

    def __init__(self, hidden: int, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        assert hidden % heads == 0, f"hidden ({hidden}) must be divisible by heads ({heads})"
        self.hidden = hidden
        self.heads = heads
        # edge_dim=1 (chain order difference)
        self.gatv2 = GATv2Conv(
            in_channels=hidden,
            out_channels=hidden // heads,
            heads=heads,
            concat=True,          # output = heads × (hidden//heads) = hidden
            dropout=dropout,
            edge_dim=1,
            add_self_loops=False,
        )
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def _build_chain_graph(
        self,
        chain_to_graph: torch.Tensor,
        max_chains_per_prot: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build fully-connected within-protein chain graph on-the-fly.

        Returns:
            edge_index: [2, E]
            edge_attr:  [E, 1] normalized chain-order difference
        """
        device = chain_to_graph.device
        N = chain_to_graph.size(0)
        src_list, dst_list, attr_list = [], [], []

        B = int(chain_to_graph.max().item()) + 1 if N > 0 else 0
        for b in range(B):
            idxs = (chain_to_graph == b).nonzero(as_tuple=True)[0]
            M = idxs.size(0)
            if M < 2:
                continue
            # All pairs (i→j) where i≠j
            for ii in range(M):
                for jj in range(M):
                    if ii == jj:
                        continue
                    src_list.append(idxs[ii].item())
                    dst_list.append(idxs[jj].item())
                    # Edge feature: normalized chain-order difference
                    attr_list.append(abs(ii - jj) / max(M - 1, 1))

        if not src_list:
            # No edges (all monomers in this batch)
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
            edge_attr = torch.zeros(0, 1, dtype=torch.float32, device=device)
        else:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
            edge_attr = torch.tensor(attr_list, dtype=torch.float32, device=device).unsqueeze(1)

        return edge_index, edge_attr

    def forward(
        self,
        chain_embs: torch.Tensor,     # [N_chains, hidden]
        chain_to_graph: torch.Tensor,  # [N_chains]
    ) -> torch.Tensor:
        edge_index, edge_attr = self._build_chain_graph(chain_to_graph)

        if edge_index.size(1) == 0:
            # No inter-chain edges: skip aggregation, apply just LayerNorm
            return chain_embs

        out = self.gatv2(chain_embs, edge_index, edge_attr)    # [N_chains, hidden]
        out = self.dropout(out)
        return self.norm(chain_embs + out)  # residual connection


# ════════════════════════════════════════════════════════════════
#  Multi-Head CC Context Attention
# ════════════════════════════════════════════════════════════════

class MultiHeadCCContextAttention(nn.Module):
    """
    Multi-head cross-attention from the protein embedding to per-chain embeddings.

    Each head learns to attend to different aspects of the chain ensemble
    (e.g., one head for transmembrane chains, one for soluble subunits).

    Uses sparse softmax (PyG) so variable-length chain sets work correctly
    with batched proteins without padding.

    Returns context [B, hidden] — the attended chain summary for the CC head.
    """

    def __init__(self, protein_dim: int, chain_dim: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        assert chain_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = chain_dim // n_heads
        self.scale = self.head_dim ** 0.5

        self.query_proj = nn.Linear(protein_dim, chain_dim)
        self.key_proj   = nn.Linear(chain_dim, chain_dim)
        self.value_proj = nn.Linear(chain_dim, chain_dim)
        self.out_proj   = nn.Sequential(
            nn.Linear(chain_dim, chain_dim),
            nn.LayerNorm(chain_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        protein_emb: torch.Tensor,     # [B, protein_dim]
        chain_embs: torch.Tensor,       # [N_chains, chain_dim]
        chain_to_graph: torch.Tensor,   # [N_chains] — graph index per chain
    ) -> torch.Tensor:
        N = chain_embs.size(0)

        # Project
        q = self.query_proj(protein_emb[chain_to_graph])  # [N, chain_dim]
        k = self.key_proj(chain_embs)                      # [N, chain_dim]
        v = self.value_proj(chain_embs)                    # [N, chain_dim]

        # Reshape for multi-head: [N, n_heads, head_dim]
        q = q.view(N, self.n_heads, self.head_dim)
        k = k.view(N, self.n_heads, self.head_dim)
        v = v.view(N, self.n_heads, self.head_dim)

        # Compute per-head context using sparse softmax
        head_contexts = []
        for h in range(self.n_heads):
            score = (q[:, h] * k[:, h]).sum(dim=-1, keepdim=True) / self.scale  # [N, 1]
            attn = softmax(score, chain_to_graph)                                 # [N, 1]
            ctx_h = global_add_pool(attn * v[:, h], chain_to_graph)              # [B, head_dim]
            head_contexts.append(ctx_h)

        context = torch.cat(head_contexts, dim=-1)   # [B, chain_dim]
        return self.out_proj(context)


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv15
# ════════════════════════════════════════════════════════════════

class ProteinGNNv15(nn.Module):
    """
    ProteinGNN v15 — Chain-GATv2 + Multi-head CC cross-attention + Chain broad head.

    Architecture (use_chain_pool=True):
        chain_emb(chain_idx) → concat node features → 48-d
        NodeEncoder (48 → hidden=256)
        ESM2GatedFusion (optional)
        EdgeEncoder (5 → hidden)
        DualConvBlock × 4

        Branch 1 — residue pooling (preserved from v11):
            GatedAttPool ⊕ MeanPool ⊕ MaxPool → PoolFusion → [B, hidden]

        Branch 2 — chain-aware pooling (enhanced from v13):
            ChainAttentionPool → chain_embs [N_chains, hidden]
            ChainGATv2         → chain_embs [N_chains, hidden]  ← NEW
            ProteinChainPool   → protein_chain_emb [B, hidden]
            chain_proj         → [B, hidden]

        Merge: protein_emb = concat(Branch1, Branch2)  → [B, 2*hidden]

        CC cross-attention (4-head) → cc_context [B, hidden]
        cc_input = concat(protein_emb, cc_context) → [B, 3*hidden]

        MF head (protein_emb)   → mf_logits  [B, n_mf]
        BP head (protein_emb)   → bp_logits  [B, n_bp]
        CC head (cc_input)      → cc_logits  [B, n_cc]
        Chain broad head (chain_embs) → chain_cc_logits [N_chains, n_broad_cc]  ← NEW

    Forward returns:
        mf_logits, bp_logits, cc_logits, chain_cc_logits, chain_to_graph
    """

    def __init__(
        self,
        node_dim: int = V15_NODE_DIM,
        edge_dim: int = V15_EDGE_DIM,
        hidden: int = V15_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_broad_cc: int = 30,
        n_layers: int = V15_LAYERS,
        heads: int = V15_HEADS,
        chain_heads: int = V15_CHAIN_HEADS,
        cc_att_heads: int = V15_CC_ATT_HEADS,
        dropout: float = V15_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V15_LABEL_EMB,
        chain_emb_dim: int = V15_CHAIN_EMB,
        max_chains: int = V15_MAX_CHAINS,
        esm_dim: int = V15_ESM2_DIM,
        use_chain_pool: bool = True,
        use_gradient_checkpointing: bool = True,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
    ):
        super().__init__()

        self.hidden = hidden
        self.use_chain_pool = use_chain_pool
        self.use_label_embed = use_label_embed
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.max_chains = max_chains
        self.chain_emb_dim = chain_emb_dim
        self.n_broad_cc = n_broad_cc

        self.config = {
            'node_dim': node_dim, 'edge_dim': edge_dim, 'hidden': hidden,
            'n_mf': n_mf, 'n_bp': n_bp, 'n_cc': n_cc, 'n_broad_cc': n_broad_cc,
            'n_layers': n_layers, 'heads': heads,
            'chain_heads': chain_heads, 'cc_att_heads': cc_att_heads,
            'dropout': dropout, 'use_label_embed': use_label_embed,
            'label_emb_dim': label_emb_dim, 'chain_emb_dim': chain_emb_dim,
            'max_chains': max_chains, 'esm_dim': esm_dim,
            'use_chain_pool': use_chain_pool, 'version': 'v15',
        }

        # ── Backbone (same as v13) ────────────────────────────────

        self.chain_embedding = nn.Embedding(max_chains, chain_emb_dim)

        enc_input = node_dim + chain_emb_dim   # 48
        self.node_enc = nn.Sequential(
            nn.Linear(enc_input, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.esm_fusion = ESM2GatedFusion(esm_dim, hidden, dropout)

        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList([
            DualConvBlock(hidden, heads, hidden, dropout)
            for _ in range(n_layers)
        ])

        # ── Branch 1: Triple residue pooling ─────────────────────

        self.gated_pool = GatedAttentionPool(hidden)
        self.pool_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Branch 2: Chain pooling (enhanced) ───────────────────

        if use_chain_pool:
            self.chain_attn_pool   = ChainAttentionPool(hidden)
            self.chain_gatv2       = ChainGATv2(hidden, heads=chain_heads, dropout=dropout)
            self.protein_chain_pool = ProteinChainPool(hidden)
            self.chain_proj = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # CC cross-attention (4-head)
            self.cc_context_attn = MultiHeadCCContextAttention(
                protein_dim=hidden * 2,   # concat of Branch 1 + Branch 2
                chain_dim=hidden,
                n_heads=cc_att_heads,
                dropout=dropout,
            )

            mf_bp_in = hidden * 2   # [residue_emb ‖ chain_emb]
            cc_in    = hidden * 3   # [residue_emb ‖ chain_emb ‖ cc_context]
        else:
            mf_bp_in = hidden
            cc_in    = hidden

        # ── Classification heads ──────────────────────────────────

        if use_label_embed:
            self.head_mf = LabelEmbeddingHead(mf_bp_in, n_mf, label_emb_dim, init_embeddings_mf)
            self.head_bp = LabelEmbeddingHead(mf_bp_in, n_bp, label_emb_dim, init_embeddings_bp)
            self.head_cc = LabelEmbeddingHead(cc_in,    n_cc, label_emb_dim, init_embeddings_cc)
        else:
            self.head_mf = self._mlp_head(mf_bp_in, n_mf, dropout)
            self.head_bp = self._mlp_head(mf_bp_in, n_bp, dropout)
            self.head_cc = self._mlp_head(cc_in,    n_cc, dropout)

        # ── Chain broad CC head (NEW) ─────────────────────────────
        # Predicts over broad CC ancestor terms only (n_broad_cc << n_cc)
        if use_chain_pool and n_broad_cc > 0:
            self.chain_broad_head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, n_broad_cc),
            )
        else:
            self.chain_broad_head = None

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _mlp_head(in_dim, n_classes, dropout):
        return nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.LayerNorm(in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, n_classes),
        )

    def _build_chain_mapping(
        self,
        batch: torch.Tensor,
        chain_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build consecutive chain_batch and chain_to_graph tensors."""
        chain_idx_c = chain_idx.clamp(0, self.max_chains - 1)
        pair = batch * self.max_chains + chain_idx_c
        unique_pairs, chain_batch = torch.unique(pair, return_inverse=True)
        chain_to_graph = unique_pairs.div(self.max_chains, rounding_mode='floor')
        return chain_batch, chain_to_graph

    def _encode_nodes(self, x, edge_index, edge_attr, chain_idx, esm_emb):
        """Shared node encoding: chain emb → node enc → ESM2 fusion → GNN blocks."""
        if chain_idx is not None:
            ci = chain_idx.clamp(0, self.max_chains - 1)
        else:
            ci = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        chain_emb = self.chain_embedding(ci)
        x = torch.cat([x, chain_emb], dim=-1)
        h = self.node_enc(x)
        h = self.esm_fusion(h, esm_emb)

        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=h.device)

        for block in self.blocks:
            if self.training and self.use_gradient_checkpointing and torch.is_grad_enabled():
                h = grad_checkpoint(block, h, edge_index, e, use_reentrant=False)
            else:
                h = block(h, edge_index, e)
        return h

    # ── Forward ──────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        chain_idx: Optional[torch.Tensor] = None,
        esm_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:          [N, 40]       node features
            edge_index: [2, E]        edge connectivity
            batch:      [N]           graph index per node
            edge_attr:  [E, 5]        edge features (optional)
            chain_idx:  [N]           chain index per node (optional)
            esm_emb:    [N, esm_dim]  ESM2 per-residue embeddings (optional)

        Returns:
            mf_logits:       [B, n_mf]
            bp_logits:       [B, n_bp]
            cc_logits:       [B, n_cc]
            chain_cc_logits: [N_chains, n_broad_cc]  (zeros if use_chain_pool=False)
            chain_to_graph:  [N_chains]               (zeros if use_chain_pool=False)
        """
        B = int(batch.max().item()) + 1

        # ── GNN backbone ──────────────────────────────────────────
        h = self._encode_nodes(x, edge_index, edge_attr, chain_idx, esm_emb)

        # ── Branch 1: Residue-level triple pooling ────────────────
        gp = self.gated_pool(h, batch)
        mp = global_mean_pool(h, batch)
        xp = global_max_pool(h, batch)
        protein_residue_emb = self.pool_fuse(
            torch.cat([gp, mp, xp], dim=-1)
        )  # [B, hidden]

        # ── Branch 2: Chain-aware pooling ─────────────────────────
        if self.use_chain_pool and chain_idx is not None:
            chain_batch, chain_to_graph = self._build_chain_mapping(batch, chain_idx)

            # Step 1: Pool residues → chain embeddings
            chain_embs = self.chain_attn_pool(h, chain_batch)   # [N_chains, hidden]

            # Step 2: Chain-level GATv2 (inter-chain message passing) ← NEW
            chain_embs = self.chain_gatv2(chain_embs, chain_to_graph)

            # Step 3: Pool chains → protein
            protein_chain_emb = self.protein_chain_pool(chain_embs, chain_to_graph)
            protein_chain_emb = self.chain_proj(protein_chain_emb)  # [B, hidden]

            # Merge branches
            protein_emb = torch.cat([protein_residue_emb, protein_chain_emb], dim=-1)  # [B, 2*hidden]

            # CC multi-head cross-attention context
            cc_context = self.cc_context_attn(protein_emb, chain_embs, chain_to_graph)  # [B, hidden]
            cc_input = torch.cat([protein_emb, cc_context], dim=-1)  # [B, 3*hidden]

            # Chain broad head
            if self.chain_broad_head is not None:
                chain_cc_logits = self.chain_broad_head(chain_embs)  # [N_chains, n_broad_cc]
            else:
                chain_cc_logits = torch.zeros(
                    chain_embs.size(0), self.n_broad_cc, device=h.device
                )

        elif self.use_chain_pool:
            # chain_idx is None but chain pool expected → zero-pad
            zeros = torch.zeros_like(protein_residue_emb)
            protein_emb = torch.cat([protein_residue_emb, zeros], dim=-1)
            cc_input = torch.cat([protein_emb, zeros], dim=-1)
            chain_embs = torch.zeros(B, self.hidden, device=h.device)
            chain_to_graph = torch.arange(B, device=h.device)
            chain_cc_logits = torch.zeros(B, self.n_broad_cc, device=h.device)

        else:
            # No chain pooling (ablation: identical to v11)
            protein_emb = protein_residue_emb
            cc_input = protein_residue_emb
            chain_to_graph = torch.arange(B, device=h.device)
            chain_cc_logits = torch.zeros(B, self.n_broad_cc, device=h.device)

        # ── Classification ────────────────────────────────────────
        mf_logits = self.head_mf(protein_emb)
        bp_logits = self.head_bp(protein_emb)
        cc_logits = self.head_cc(cc_input)

        return mf_logits, bp_logits, cc_logits, chain_cc_logits, chain_to_graph

    # ── Utilities ─────────────────────────────────────────────────

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        if self.use_label_embed:
            return (
                torch.norm(self.head_mf.label_emb, p=2)
                + torch.norm(self.head_bp.label_emb, p=2)
                + torch.norm(self.head_cc.label_emb, p=2)
            ) / 3.0
        return torch.zeros(1, device=next(self.parameters()).device).squeeze()

    def get_esm_gate_stats(self) -> Dict[str, float]:
        linear = self.esm_fusion.gate_net[0]
        bias = linear.bias.detach()
        return {
            'gate_bias_mean': bias.mean().item(),
            'gate_bias_std':  bias.std().item(),
            'esm_scale':      self.esm_fusion.esm_scale.item(),
        }


# ════════════════════════════════════════════════════════════════
#  Factory
# ════════════════════════════════════════════════════════════════

def create_v15_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    n_broad_cc: int = 30,
    vram_gb: float = 8.0,
    esm_dim: int = V15_ESM2_DIM,
    use_label_embed: bool = True,
    use_chain_pool: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None,
) -> ProteinGNNv15:
    """
    Create v15 model with VRAM-aware configuration.

    8 GB → hidden=256, 4 layers, 8 heads  (default)
    6 GB → hidden=192, 4 layers, 6 heads
    4 GB → hidden=128, 3 layers, 4 heads
    """
    if vram_gb >= 8.0:
        cfg = dict(hidden=256, n_layers=4, heads=8, chain_heads=4, cc_att_heads=4,
                   dropout=0.2, label_emb_dim=256)
    elif vram_gb >= 6.0:
        cfg = dict(hidden=192, n_layers=4, heads=6, chain_heads=4, cc_att_heads=4,
                   dropout=0.2, label_emb_dim=192)
    else:
        cfg = dict(hidden=128, n_layers=3, heads=4, chain_heads=2, cc_att_heads=2,
                   dropout=0.25, label_emb_dim=128)

    return ProteinGNNv15(
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc, n_broad_cc=n_broad_cc,
        esm_dim=esm_dim,
        use_label_embed=use_label_embed,
        use_chain_pool=use_chain_pool,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True,
        **cfg,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv15) -> Dict[str, int]:
    """Detailed parameter breakdown."""
    def _n(mod):
        return sum(p.numel() for p in mod.parameters() if p.requires_grad)

    d = {
        'chain_embedding':   _n(model.chain_embedding),
        'node_encoder':      _n(model.node_enc),
        'esm_fusion':        _n(model.esm_fusion),
        'edge_encoder':      _n(model.edge_enc),
        'dual_conv_blocks':  _n(model.blocks),
        'gated_pool':        _n(model.gated_pool),
        'pool_fuse':         _n(model.pool_fuse),
        'head_mf':           _n(model.head_mf),
        'head_bp':           _n(model.head_bp),
        'head_cc':           _n(model.head_cc),
    }
    if model.use_chain_pool:
        d.update({
            'chain_attn_pool':    _n(model.chain_attn_pool),
            'chain_gatv2':        _n(model.chain_gatv2),          # NEW
            'protein_chain_pool': _n(model.protein_chain_pool),
            'chain_proj':         _n(model.chain_proj),
            'cc_context_attn':    _n(model.cc_context_attn),      # 4-head
        })
    if model.chain_broad_head is not None:
        d['chain_broad_head'] = _n(model.chain_broad_head)        # NEW
    return d
