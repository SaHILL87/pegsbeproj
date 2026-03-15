"""
GNN Model for Protein Function Prediction - v13 (Hierarchical Chain-Aware Pooling)

v13 = v12 + Hierarchical Pooling (Residue → Chain → Protein)

v12 Base (preserved):
    Chain embedding (8-d) + Node features (40-d) = 48-d
    ESM2 Gated Fusion (optional, from v11)
    DualConvBlock (GCN + GATv2) × 4
    GO hierarchy-aware loss + ancestor propagation (training-level, from v12)

v13 Addition: Hierarchical Chain-Aware Pooling
================================================

Problem:
    v12 pools ALL residues globally (GatedAttention + Mean + Max),
    discarding chain-level structure. This weakens CC (Cellular Component)
    predictions because subcellular localization depends on chain identity
    and inter-chain relationships.

Solution: Two-branch pooling after GNN message passing.

    After GNN blocks:  residue_embeddings ∈ R[N_residues × hidden]

    Branch 1 (existing — preserved for MF catalytic-residue sensitivity):
        Triple pooling (Gated Attn + Mean + Max) over ALL residues
        → protein_residue_emb ∈ R[B × hidden]

    Branch 2 (NEW — chain-aware hierarchy):
        Step 1: Group residues by (graph_id, chain_id)
        Step 2: ChainAttentionPool: attention-pool residues within each chain
                → chain_embs ∈ R[N_chains_total × hidden]
        Step 3: ProteinChainPool: attention-pool chains per protein
                → protein_chain_emb ∈ R[B × hidden]

    Fusion:
        protein_emb = concat(protein_residue_emb, protein_chain_emb)
                    ∈ R[B × 2·hidden]

    Ontology Heads:
        MF head: LabelEmb(protein_emb)   — catalytic / binding residues
        BP head: LabelEmb(protein_emb)   — evolutionary + structural
        CC head: LabelEmb(concat(protein_emb, cc_context))
                 where cc_context = CrossAttention(protein_emb, chain_embs)
                 ∈ R[B × 3·hidden]   — maximal chain-level information

Ablation toggle:
    use_chain_pool=False → identical to v11/v12 architecture.

Graph Compatibility:
    Reuses exact same v10 graph format (no graph changes).
    Requires chain_idx tensor per node (present since v10).

Backward Compatibility:
    Same forward() signature as v11/v12.
    When use_chain_pool=False, architecture = v11.

Parameter Overhead (use_chain_pool=True, hidden=192):
    Chain attention pool:     ~37K
    Protein chain pool:       ~37K
    Chain projection:         ~37K
    CC context attention:     ~185K
    Head dimension increase:  ~147K
    Total delta:              ~443K (+24% over v11's ~1.83M)
    v13 total:                ~2.27M (fits 8 GB VRAM easily)

8GB VRAM Configuration:
    hidden=192, layers=4, heads=6, batch_size=8-16
    Chain embeddings per batch: ~32 chains × 192 floats = 6 KB (negligible)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import softmax
from typing import Tuple, Optional, Dict
import numpy as np

# Reuse building blocks from v11 (no code duplication)
from model_v11 import (
    AMINO_ACIDS, AA_TO_INDEX, NUM_AMINO_ACIDS,
    V11_NODE_DIM, V11_EDGE_DIM, V11_HIDDEN_DIM, V11_LAYERS, V11_HEADS,
    V11_DROPOUT, V11_LABEL_EMB_DIM, V11_CHAIN_EMB_DIM, V11_MAX_CHAINS,
    V11_ESM2_DIM,
    GatedAttentionPool,
    DualConvBlock,
    LabelEmbeddingHead,
    ESM2GatedFusion,
)

# v13 aliases (same base hyperparameters)
V13_NODE_DIM = V11_NODE_DIM        # 40
V13_EDGE_DIM = V11_EDGE_DIM        # 5
V13_HIDDEN_DIM = V11_HIDDEN_DIM    # 192
V13_LAYERS = V11_LAYERS            # 4
V13_HEADS = V11_HEADS              # 6
V13_DROPOUT = V11_DROPOUT          # 0.2
V13_LABEL_EMB_DIM = V11_LABEL_EMB_DIM  # 192
V13_CHAIN_EMB_DIM = V11_CHAIN_EMB_DIM  # 8
V13_MAX_CHAINS = V11_MAX_CHAINS    # 64
V13_ESM2_DIM = V11_ESM2_DIM       # 1280


# ════════════════════════════════════════════════════════════════
#  Chain Attention Pool (NEW in v13)
# ════════════════════════════════════════════════════════════════
class ChainAttentionPool(nn.Module):
    """
    Gated attention pooling of residue embeddings within each chain.

    For each chain c:
        chain_emb_c = Σ_i  α_i · gate(x_i) · x_i
    where α_i = softmax(attn(x_i)) over residues i ∈ chain c.

    This captures which residues are most important for characterising
    each chain — preserving chain-level identity that global pooling loses.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor, chain_batch: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:           [N_nodes, dim] residue embeddings after GNN
            chain_batch: [N_nodes] maps each residue to a unique chain index
                         (consecutive integers, one per unique (graph, chain) pair)

        Returns:
            [num_chains_in_batch, dim] chain-level embeddings
        """
        a = softmax(self.attn(x), chain_batch)   # per-chain softmax
        g = self.gate(x)
        return global_add_pool(a * g * x, chain_batch)


# ════════════════════════════════════════════════════════════════
#  Protein Chain Pool (NEW in v13)
# ════════════════════════════════════════════════════════════════
class ProteinChainPool(nn.Module):
    """
    Gated attention pooling of chain embeddings into a single
    protein-level representation.

    For each protein p:
        protein_chain_emb_p = Σ_c  α_c · gate(chain_emb_c) · chain_emb_c
    where α_c = softmax(attn(chain_emb_c)) over chains c ∈ protein p.

    Learns which chains carry the most predictive signal.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(
        self,
        chain_embs: torch.Tensor,
        chain_to_graph: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            chain_embs:     [num_chains, dim] per-chain embeddings
            chain_to_graph: [num_chains] maps each chain to its graph index in batch

        Returns:
            [B, dim] protein-level chain-aware embedding
        """
        a = softmax(self.attn(chain_embs), chain_to_graph)
        g = self.gate(chain_embs)
        return global_add_pool(a * g * chain_embs, chain_to_graph)


# ════════════════════════════════════════════════════════════════
#  CC Context Attention (NEW in v13)
# ════════════════════════════════════════════════════════════════
class CCContextAttention(nn.Module):
    """
    Cross-attention from the protein embedding to per-chain embeddings,
    producing a chain-aware context vector specifically for the CC head.

    Mechanism:
        For each protein b:
            query  = W_q · protein_emb_b   (expanded to each chain)
            key    = W_k · chain_emb_c
            value  = W_v · chain_emb_c
            score  = (query · key) / √d    (per-chain)
            attn   = softmax(score)         (over chains of protein b)
            context_b = Σ_c  attn_c · value_c

    This lets the CC head dynamically attend to the most localization-
    informative chains (e.g., transmembrane vs. soluble subunits).
    """

    def __init__(self, protein_dim: int, chain_dim: int):
        super().__init__()
        self.query_proj = nn.Linear(protein_dim, chain_dim)
        self.key_proj = nn.Linear(chain_dim, chain_dim)
        self.value_proj = nn.Linear(chain_dim, chain_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(chain_dim, chain_dim),
            nn.LayerNorm(chain_dim),
            nn.GELU(),
        )

    def forward(
        self,
        protein_emb: torch.Tensor,
        chain_embs: torch.Tensor,
        chain_to_graph: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            protein_emb:    [B, protein_dim]  merged protein representation
            chain_embs:     [num_chains, chain_dim]  per-chain embeddings
            chain_to_graph: [num_chains]  maps each chain to its graph

        Returns:
            [B, chain_dim]  chain-aware context for CC prediction
        """
        # Expand protein embedding to match each chain
        q = self.query_proj(protein_emb[chain_to_graph])    # [num_chains, chain_dim]
        k = self.key_proj(chain_embs)                        # [num_chains, chain_dim]
        v = self.value_proj(chain_embs)                      # [num_chains, chain_dim]

        # Scaled dot-product attention
        scale = k.size(-1) ** 0.5
        score = (q * k).sum(dim=-1, keepdim=True) / scale   # [num_chains, 1]
        attn = softmax(score, chain_to_graph)                # [num_chains, 1]

        # Aggregate values per protein
        context = global_add_pool(attn * v, chain_to_graph)  # [B, chain_dim]
        return self.out_proj(context)


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv13
# ════════════════════════════════════════════════════════════════
class ProteinGNNv13(nn.Module):
    """
    Protein GNN with Hierarchical Chain-Aware Pooling.

    v13 = v11 backbone + hierarchical two-branch pooling.
    (GO-DAG awareness from v12 is applied at the *training* level,
     not the model level — so this model is independent of v12.)

    Architecture:
        chain_embedding(chain_idx) → concat with node features (48-d)
        NodeEncoder (48-d → hidden)
        ┌─ ESM2GatedFusion ← esm_emb (optional)
        DualConvBlock × n_layers
        ┌─ Branch 1: GatedAttPool ⊕ Mean ⊕ Max → PoolFusion → protein_residue_emb  [B, hidden]
        ├─ Branch 2: ChainAttPool → ProteinChainPool → chain_proj → protein_chain_emb  [B, hidden]
        └─ protein_emb = concat(Branch1, Branch2)  [B, 2·hidden]
        MF_head(protein_emb)
        BP_head(protein_emb)
        CC_head(concat(protein_emb, CCContextAttn(protein_emb, chain_embs)))  [B, 3·hidden]

    When use_chain_pool=False:
        Falls back to v11 architecture (single branch, hidden-dim heads).
    """

    def __init__(
        self,
        node_dim: int = V13_NODE_DIM,
        edge_dim: int = V13_EDGE_DIM,
        hidden: int = V13_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_layers: int = V13_LAYERS,
        heads: int = V13_HEADS,
        dropout: float = V13_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V13_LABEL_EMB_DIM,
        chain_emb_dim: int = V13_CHAIN_EMB_DIM,
        max_chains: int = V13_MAX_CHAINS,
        esm_dim: int = V13_ESM2_DIM,
        use_chain_pool: bool = True,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()

        self.use_label_embed = use_label_embed
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_chain_pool = use_chain_pool
        self.hidden = hidden
        self.chain_emb_dim = chain_emb_dim
        self.esm_dim = esm_dim
        self.max_chains = max_chains

        # --- Stored config (for checkpoint serialisation) ---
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
            'use_label_embed': use_label_embed,
            'label_emb_dim': label_emb_dim,
            'chain_emb_dim': chain_emb_dim,
            'max_chains': max_chains,
            'esm_dim': esm_dim,
            'use_chain_pool': use_chain_pool,
            'version': 'v13',
        }

        # ── Backbone (identical to v11) ─────────────────────────

        # Chain embedding (from v10)
        self.chain_embedding = nn.Embedding(max_chains, chain_emb_dim)

        # Node encoder (input = 40 + 8 = 48, same as v10/v11)
        enc_input_dim = node_dim + chain_emb_dim
        self.node_enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ESM2 gated fusion (from v11)
        self.esm_fusion = ESM2GatedFusion(esm_dim, hidden, dropout)

        # Edge encoder
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
        )

        # Dual-conv blocks
        self.blocks = nn.ModuleList([
            DualConvBlock(hidden, heads, hidden, dropout)
            for _ in range(n_layers)
        ])

        # ── Branch 1: Triple pooling over residues (same as v11) ──

        self.gated_pool = GatedAttentionPool(hidden)
        self.pool_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Branch 2: Chain-aware hierarchical pooling (NEW) ─────

        if use_chain_pool:
            # Residues → Chains
            self.chain_attn_pool = ChainAttentionPool(hidden)

            # Chains → Protein
            self.protein_chain_pool = ProteinChainPool(hidden)

            # Projection for chain branch output
            self.chain_proj = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # CC-specific cross-attention (protein → chains)
            self.cc_context_attn = CCContextAttention(
                protein_dim=hidden * 2,   # concat of residue + chain branches
                chain_dim=hidden,
            )

            # Head input dimensions with chain pooling
            mf_bp_in_dim = hidden * 2     # residue_emb ‖ chain_emb
            cc_in_dim = hidden * 3         # residue_emb ‖ chain_emb ‖ cc_context
        else:
            # No chain pooling → same as v11
            mf_bp_in_dim = hidden
            cc_in_dim = hidden

        # ── Classification heads ─────────────────────────────────

        if use_label_embed:
            self.head_mf = LabelEmbeddingHead(
                mf_bp_in_dim, n_mf, label_emb_dim, init_embeddings_mf
            )
            self.head_bp = LabelEmbeddingHead(
                mf_bp_in_dim, n_bp, label_emb_dim, init_embeddings_bp
            )
            self.head_cc = LabelEmbeddingHead(
                cc_in_dim, n_cc, label_emb_dim, init_embeddings_cc
            )
        else:
            self.head_mf = self._make_mlp_head(mf_bp_in_dim, n_mf, dropout)
            self.head_bp = self._make_mlp_head(mf_bp_in_dim, n_bp, dropout)
            self.head_cc = self._make_mlp_head(cc_in_dim, n_cc, dropout)

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _make_mlp_head(in_dim: int, n_classes: int, dropout: float):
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
        """
        Build consecutive chain indices and chain→graph mapping.

        Args:
            batch:     [N_nodes] graph index per node
            chain_idx: [N_nodes] chain index per node (within each graph)

        Returns:
            chain_batch:    [N_nodes]       consecutive chain index per node
            chain_to_graph: [num_chains]    graph index per chain
        """
        chain_idx_clamped = chain_idx.clamp(0, self.max_chains - 1)
        pair = batch * self.max_chains + chain_idx_clamped
        unique_pairs, chain_batch = torch.unique(pair, return_inverse=True)
        chain_to_graph = unique_pairs.div(self.max_chains, rounding_mode='floor')
        return chain_batch, chain_to_graph

    def _encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        chain_idx: Optional[torch.Tensor],
        esm_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Shared node encoding: chain emb → node enc → ESM2 fusion → GNN blocks."""
        # Chain embedding
        if chain_idx is not None:
            ci = chain_idx.clamp(0, self.max_chains - 1)
            chain_emb = self.chain_embedding(ci)
            x = torch.cat([x, chain_emb], dim=-1)
        else:
            dummy = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            chain_emb = self.chain_embedding(dummy)
            x = torch.cat([x, chain_emb], dim=-1)

        # Node encoder (48-d → hidden)
        h = self.node_enc(x)

        # ESM2 gated fusion (optional)
        h = self.esm_fusion(h, esm_emb)

        # Edge encoding
        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=h.device)

        # Dual-conv blocks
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with hierarchical chain-aware pooling.

        Signature identical to v11 — drop-in compatible.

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
        # ── GNN backbone ── (shared)
        h = self._encode_nodes(x, edge_index, edge_attr, chain_idx, esm_emb)

        # ═══ Branch 1: Residue-level triple pooling (same as v11) ═══
        gp = self.gated_pool(h, batch)
        mp = global_mean_pool(h, batch)
        xp = global_max_pool(h, batch)
        protein_residue_emb = self.pool_fuse(
            torch.cat([gp, mp, xp], dim=-1)
        )  # [B, hidden]

        # ═══ Branch 2: Chain-aware pooling (NEW in v13) ═══
        if self.use_chain_pool and chain_idx is not None:
            chain_batch, chain_to_graph = self._build_chain_mapping(batch, chain_idx)

            # Step 1: Pool residues within each chain
            chain_embs = self.chain_attn_pool(h, chain_batch)   # [num_chains, hidden]

            # Step 2: Pool chains per protein
            protein_chain_emb = self.protein_chain_pool(
                chain_embs, chain_to_graph
            )  # [B, hidden]
            protein_chain_emb = self.chain_proj(protein_chain_emb)

            # Merge both branches
            protein_emb = torch.cat(
                [protein_residue_emb, protein_chain_emb], dim=-1
            )  # [B, 2·hidden]

            # CC cross-attention context
            cc_context = self.cc_context_attn(
                protein_emb, chain_embs, chain_to_graph
            )  # [B, hidden]
            cc_input = torch.cat(
                [protein_emb, cc_context], dim=-1
            )  # [B, 3·hidden]

        elif self.use_chain_pool:
            # chain_idx is None but model expects chain pooling → zero-pad
            zeros = torch.zeros_like(protein_residue_emb)
            protein_emb = torch.cat(
                [protein_residue_emb, zeros], dim=-1
            )  # [B, 2·hidden]
            cc_input = torch.cat(
                [protein_emb, zeros], dim=-1
            )  # [B, 3·hidden]
        else:
            # No chain pooling — identical to v11
            protein_emb = protein_residue_emb     # [B, hidden]
            cc_input = protein_residue_emb        # [B, hidden]

        # ── Classification ──
        mf_logits = self.head_mf(protein_emb)
        bp_logits = self.head_bp(protein_emb)
        cc_logits = self.head_cc(cc_input)

        return mf_logits, bp_logits, cc_logits

    # ── Utility methods ──────────────────────────────────────────

    def get_graph_embedding(
        self, x, edge_index, batch, edge_attr=None, chain_idx=None, esm_emb=None
    ) -> torch.Tensor:
        """Get the protein-level embedding (before classification heads)."""
        h = self._encode_nodes(x, edge_index, edge_attr, chain_idx, esm_emb)

        gp = self.gated_pool(h, batch)
        mp = global_mean_pool(h, batch)
        xp = global_max_pool(h, batch)
        protein_residue_emb = self.pool_fuse(torch.cat([gp, mp, xp], dim=-1))

        if self.use_chain_pool and chain_idx is not None:
            chain_batch, chain_to_graph = self._build_chain_mapping(batch, chain_idx)
            chain_embs = self.chain_attn_pool(h, chain_batch)
            protein_chain_emb = self.protein_chain_pool(chain_embs, chain_to_graph)
            protein_chain_emb = self.chain_proj(protein_chain_emb)
            return torch.cat([protein_residue_emb, protein_chain_emb], dim=-1)
        elif self.use_chain_pool:
            zeros = torch.zeros_like(protein_residue_emb)
            return torch.cat([protein_residue_emb, zeros], dim=-1)
        else:
            return protein_residue_emb

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """L2 regularization on label embeddings (works with both head types)."""
        if self.use_label_embed:
            mf_l2 = torch.norm(self.head_mf.label_emb, p=2)
            bp_l2 = torch.norm(self.head_bp.label_emb, p=2)
            cc_l2 = torch.norm(self.head_cc.label_emb, p=2)
            return (mf_l2 + bp_l2 + cc_l2) / 3.0
        return torch.tensor(0.0, device=next(self.parameters()).device)

    def get_esm_gate_stats(self) -> Dict[str, float]:
        """Get ESM2 gate statistics (for monitoring fusion balance)."""
        gate_net = self.esm_fusion.gate_net
        linear = gate_net[0]
        bias = linear.bias.detach()
        return {
            'gate_bias_mean': bias.mean().item(),
            'gate_bias_std': bias.std().item(),
            'esm_scale': self.esm_fusion.esm_scale.item(),
        }

    def get_chain_pool_stats(self) -> Dict[str, float]:
        """Get chain pooling attention statistics (for monitoring)."""
        if not self.use_chain_pool:
            return {}
        chain_gate = self.chain_attn_pool.gate[0]   # Linear layer
        prot_gate = self.protein_chain_pool.gate[0]  # Linear layer
        return {
            'chain_attn_gate_bias_mean': chain_gate.bias.detach().mean().item(),
            'chain_attn_gate_bias_std': chain_gate.bias.detach().std().item(),
            'protein_chain_gate_bias_mean': prot_gate.bias.detach().mean().item(),
            'protein_chain_gate_bias_std': prot_gate.bias.detach().std().item(),
        }


# ════════════════════════════════════════════════════════════════
#  Factory Functions
# ════════════════════════════════════════════════════════════════

def create_v13_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 8.0,
    esm_dim: int = V13_ESM2_DIM,
    use_label_embed: bool = True,
    use_chain_pool: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None,
) -> ProteinGNNv13:
    """
    Create v13 model with VRAM-aware configuration.

    8 GB → hidden=192, 4 layers, 6 heads  (default, fits comfortably)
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

    return ProteinGNNv13(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        use_label_embed=use_label_embed,
        label_emb_dim=config['label_emb_dim'],
        chain_emb_dim=V13_CHAIN_EMB_DIM,
        max_chains=V13_MAX_CHAINS,
        esm_dim=esm_dim,
        use_chain_pool=use_chain_pool,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True,
    )


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv13) -> Dict[str, int]:
    """Detailed parameter breakdown per component."""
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

    if model.use_chain_pool:
        counts['chain_attn_pool'] = sum(
            p.numel() for p in model.chain_attn_pool.parameters() if p.requires_grad
        )
        counts['protein_chain_pool'] = sum(
            p.numel() for p in model.protein_chain_pool.parameters() if p.requires_grad
        )
        counts['chain_proj'] = sum(
            p.numel() for p in model.chain_proj.parameters() if p.requires_grad
        )
        counts['cc_context_attn'] = sum(
            p.numel() for p in model.cc_context_attn.parameters() if p.requires_grad
        )

    counts['head_mf'] = sum(
        p.numel() for p in model.head_mf.parameters() if p.requires_grad
    )
    counts['head_bp'] = sum(
        p.numel() for p in model.head_bp.parameters() if p.requires_grad
    )
    counts['head_cc'] = sum(
        p.numel() for p in model.head_cc.parameters() if p.requires_grad
    )
    return counts


# ════════════════════════════════════════════════════════════════
#  Self-Test
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Testing ProteinGNNv13 (Hierarchical Chain-Aware Pooling)...")
    print("=" * 70)

    # ── Test 1: v13 with chain pooling ──
    model = create_v13_model(vram_gb=8.0, esm_dim=1280, use_chain_pool=True)

    print(f"\nModel configuration (use_chain_pool=True):")
    for k, v in model.config.items():
        print(f"  {k}: {v}")

    total_params = count_parameters(model)
    print(f"\nTotal parameters: {total_params:,}")

    print("\nParameter breakdown:")
    for name, cnt in count_layer_parameters(model).items():
        pct = 100.0 * cnt / total_params
        print(f"  {name}: {cnt:,} ({pct:.1f}%)")

    # Synthetic data (batch of 4 proteins, 2 chains each)
    batch_size = 4
    nodes_per_protein = 25
    num_nodes = batch_size * nodes_per_protein
    num_edges = num_nodes * 5

    x = torch.randn(num_nodes, V13_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V13_EDGE_DIM)
    batch = torch.repeat_interleave(
        torch.arange(batch_size), nodes_per_protein
    )
    # 2 chains per protein: first half chain 0, second half chain 1
    chain_idx = torch.cat([
        torch.cat([
            torch.zeros(nodes_per_protein // 2, dtype=torch.long),
            torch.ones(nodes_per_protein - nodes_per_protein // 2, dtype=torch.long),
        ])
        for _ in range(batch_size)
    ])
    esm_emb = torch.randn(num_nodes, 1280)

    model.eval()

    # Forward with ESM2 + chain pool
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr,
                           chain_idx=chain_idx, esm_emb=esm_emb)
    print(f"\nTest 1: Forward WITH chain pooling + ESM2:")
    print(f"  Nodes: {num_nodes}, Chains: {batch_size * 2}")
    print(f"  MF: {mf.shape}, BP: {bp.shape}, CC: {cc.shape}")

    # Forward without ESM2
    with torch.no_grad():
        mf2, bp2, cc2 = model(x, edge_index, batch, edge_attr,
                               chain_idx=chain_idx, esm_emb=None)
    print(f"\nTest 2: Forward WITH chain pooling, WITHOUT ESM2:")
    print(f"  MF: {mf2.shape}, BP: {bp2.shape}, CC: {cc2.shape}")

    # Forward without chain_idx (graceful fallback)
    with torch.no_grad():
        mf3, bp3, cc3 = model(x, edge_index, batch, edge_attr,
                               chain_idx=None, esm_emb=esm_emb)
    print(f"\nTest 3: Forward WITH chain_pool=True but chain_idx=None (zero-pad fallback):")
    print(f"  MF: {mf3.shape}, BP: {bp3.shape}, CC: {cc3.shape}")

    # Graph embedding
    with torch.no_grad():
        emb = model.get_graph_embedding(x, edge_index, batch, edge_attr,
                                         chain_idx, esm_emb)
    print(f"\nTest 4: Graph embedding: {emb.shape}  (expected [4, {model.hidden * 2}])")

    # Chain pool stats
    stats = model.get_chain_pool_stats()
    print(f"\nTest 5: Chain pool stats: {stats}")

    # ESM gate stats
    esm_stats = model.get_esm_gate_stats()
    print(f"  ESM gate stats:    {esm_stats}")

    # ── Test 6: Ablation (use_chain_pool=False) ──
    model_ncp = create_v13_model(vram_gb=8.0, esm_dim=1280, use_chain_pool=False)
    ncp_params = count_parameters(model_ncp)
    print(f"\nTest 6: Ablation model (use_chain_pool=False):")
    print(f"  Parameters: {ncp_params:,}")

    with torch.no_grad():
        mf4, bp4, cc4 = model_ncp(x, edge_index, batch, edge_attr,
                                    chain_idx=chain_idx, esm_emb=esm_emb)
    print(f"  MF: {mf4.shape}, BP: {bp4.shape}, CC: {cc4.shape}")

    # ── Comparison with v11 ──
    try:
        from model_v11 import create_v11_model
        from model_v11 import count_parameters as count_v11_params
        v11_model = create_v11_model(vram_gb=8.0, esm_dim=1280)
        v11_params = count_v11_params(v11_model)
    except ImportError:
        v11_params = None

    print(f"\n{'='*70}")
    print("Parameter comparison:")
    if v11_params:
        delta_cp = total_params - v11_params
        delta_ncp = ncp_params - v11_params
        print(f"  v11:                        {v11_params:,}")
        print(f"  v13 (chain_pool=True):      {total_params:,}  (+{delta_cp:,}, +{100*delta_cp/v11_params:.1f}%)")
        print(f"  v13 (chain_pool=False):     {ncp_params:,}  (≈ v11, delta={delta_ncp:+,})")
    else:
        print(f"  v13 (chain_pool=True):      {total_params:,}")
        print(f"  v13 (chain_pool=False):     {ncp_params:,}")
    print(f"{'='*70}")

    # Memory estimate
    param_mb = total_params * 4 / (1024**2)  # float32
    grad_mb = param_mb  # gradients same size
    optim_mb = param_mb * 2  # AdamW has 2 states
    total_mb = param_mb + grad_mb + optim_mb
    print(f"\nEstimated model memory (float32):")
    print(f"  Parameters:  {param_mb:.1f} MB")
    print(f"  Gradients:   {grad_mb:.1f} MB")
    print(f"  Optimizer:   {optim_mb:.1f} MB")
    print(f"  Total:       {total_mb:.1f} MB  (of 8192 MB VRAM)")
    print(f"  Utilization: {100*total_mb/8192:.1f}%")

    print("\n✓ All v13 model tests passed!")
