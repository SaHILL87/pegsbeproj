"""
GNN Model for Protein Function Prediction - v11 (ESM2-Enhanced Inter-Chain Geometry Aware)

v11 = v10 + ESM2 Per-Residue Embeddings via Gated Fusion

v10 Base Architecture (preserved):
    Chain embedding (8-d) + Node features (40-d) = 48-d
    DualConvBlock (GCN + GATv2) × 4
    Triple pooling (Gated Attention + Mean + Max)
    Multi-head label embedding (MF, BP, CC)

v11 Addition: ESM2 Embedding Gated Fusion
================================================
At the node level (BEFORE dual-conv blocks), v11 fuses two representations:

  1. Handcrafted pathway (same as v10):
     [40-d features + 8-d chain_emb] → NodeEncoder → hidden-dim

  2. ESM2 pathway (NEW):
     [esm_dim (e.g., 1280)] → ESM_Projection → hidden-dim

  3. Gated fusion:
     gate = sigmoid(Linear(hidden*2, hidden))
     fused = gate * esm_proj + (1 - gate) * handcraft_proj

  The gate is learned per-node, per-feature — the model learns to weight
  ESM2 vs handcrafted features optimally for each residue.

Backward Compatibility:
    If no ESM2 embeddings are passed (esm_emb=None), the model falls back
    to v10 behavior (handcrafted features only, gate disabled).

Expected Improvement:
    ESM2 captures evolutionary, structural, and functional patterns from
    ~250M protein sequences. This should particularly help:
    - CC (Cellular Component): sequence-level signals for localization
    - BP (Biological Process): evolutionary conservation patterns
    - MF (Molecular Function): active site / binding motifs

Parameter Overhead:
    ESM2 fusion adds ~5-7% params:
      esm_proj:  Linear(1280, 192) + LN + GELU ≈ 246K
      gate:      Linear(384, 192)                ≈  74K
      Total:     ~320K new params (v10 base: 1,511K → v11: ~1,831K)
    
8GB VRAM Configuration:
    Same as v10: hidden=192, layers=4, heads=6, batch_size=8
    ESM2 embeddings are pre-computed (not in VRAM during training)
    Per-batch ESM2 tensor: ~8 proteins × ~300 residues × 1280 floats ≈ 12 MB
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

# Node/Edge dims (same as v10)
V11_NODE_DIM = 40  # 20 (one-hot) + 8 (physicochemical) + 12 (structural)
V11_EDGE_DIM = 5   # distance + seq_sep + backbone + local + decay

# Chain embedding (same as v10)
V11_CHAIN_EMB_DIM = 8
V11_MAX_CHAINS = 64

# Architecture (same as v10 base)
V11_HIDDEN_DIM = 192
V11_LAYERS = 4
V11_HEADS = 6
V11_DROPOUT = 0.2
V11_LABEL_EMB_DIM = 192

# ESM2 (NEW in v11)
V11_ESM2_DIM = 1280  # Default: esm2_t33_650M_UR50D


# ════════════════════════════════════════════════════════════════
#  Gated Attention Pooling (same as v10/v9)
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
#  Dual Convolution Block (same as v10/v9)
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
#  Label Embedding Head (same as v10/v9)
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
#  ESM2 Gated Fusion Module (NEW in v11)
# ════════════════════════════════════════════════════════════════
class ESM2GatedFusion(nn.Module):
    """
    Gated fusion between handcrafted and ESM2 node features.

    For each node, learns a per-feature gate to blend:
      fused = gate * esm_proj + (1 - gate) * handcraft

    When esm_emb is None, returns handcraft unchanged (v10 fallback).
    """

    def __init__(self, esm_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()

        # Project ESM2 embeddings to hidden dimension
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gating network: takes concat of [handcraft, esm_proj] → gate
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        # Learnable fallback bias (scalar) — when no ESM embeddings available
        # Slightly biases handcrafted features at start of training
        self.esm_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        handcraft: torch.Tensor,
        esm_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            handcraft: [N, hidden] — encoded handcrafted node features
            esm_emb:   [N, esm_dim] — raw ESM2 per-residue embeddings
                       If None, returns handcraft unchanged.

        Returns:
            [N, hidden] — fused node representations
        """
        if esm_emb is None:
            return handcraft

        # Project ESM2 to hidden dim
        esm_h = self.esm_proj(esm_emb)

        # Compute gate
        gate = self.gate_net(torch.cat([handcraft, esm_h], dim=-1))

        # Fused output
        scale = self.esm_scale.clamp(0.01, 1.0)
        fused = gate * (esm_h * scale) + (1.0 - gate) * handcraft

        return fused


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv11
# ════════════════════════════════════════════════════════════════
class ProteinGNNv11(nn.Module):
    """
    Protein GNN with ESM2-Enhanced Inter-Chain Geometry Awareness.

    v11 = v10 + ESM2 Gated Fusion at node level.

    Architecture:
        chain_embedding(chain_idx) → concat with node features (48-d)
        NodeEncoder (48-d → hidden)
        ┌─ ESM2GatedFusion ← esm_emb (optional)
        DualConvBlock × n_layers
        GatedAttentionPool ⊕ Mean ⊕ Max → PoolFusion
        LabelEmbeddingHead → Predictions

    If esm_emb is not provided, falls back to v10 behavior.
    """

    def __init__(
        self,
        node_dim: int = V11_NODE_DIM,
        edge_dim: int = V11_EDGE_DIM,
        hidden: int = V11_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_layers: int = V11_LAYERS,
        heads: int = V11_HEADS,
        dropout: float = V11_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V11_LABEL_EMB_DIM,
        chain_emb_dim: int = V11_CHAIN_EMB_DIM,
        max_chains: int = V11_MAX_CHAINS,
        esm_dim: int = V11_ESM2_DIM,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
        use_gradient_checkpointing: bool = True
    ):
        super().__init__()

        self.use_label_embed = use_label_embed
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.hidden = hidden
        self.chain_emb_dim = chain_emb_dim
        self.esm_dim = esm_dim

        # Config for checkpointing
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
            'version': 'v11',
        }

        # --- Chain embedding (from v10) ---
        self.chain_embedding = nn.Embedding(max_chains, chain_emb_dim)

        # --- Node encoder (input = 40 + 8 = 48, same as v10) ---
        enc_input_dim = node_dim + chain_emb_dim
        self.node_enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --- ESM2 gated fusion (NEW in v11) ---
        self.esm_fusion = ESM2GatedFusion(esm_dim, hidden, dropout)

        # --- Edge encoder ---
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
        )

        # --- Dual-conv blocks ---
        self.blocks = nn.ModuleList([
            DualConvBlock(hidden, heads, hidden, dropout)
            for _ in range(n_layers)
        ])

        # --- Triple pooling ---
        self.gated_pool = GatedAttentionPool(hidden)
        self.pool_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --- Classification heads ---
        if use_label_embed:
            self.classifier = MultiHeadLabelEmbedding(
                hidden, n_mf, n_bp, n_cc, label_emb_dim,
                init_embeddings_mf, init_embeddings_bp, init_embeddings_cc
            )
        else:
            self.classifier = nn.ModuleDict({
                'mf': self._make_mlp_head(hidden, n_mf, dropout),
                'bp': self._make_mlp_head(hidden, n_bp, dropout),
                'cc': self._make_mlp_head(hidden, n_cc, dropout),
            })

    def _make_mlp_head(self, in_dim, n_classes, dropout):
        return nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.LayerNorm(in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, n_classes),
        )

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
        Forward pass with optional ESM2 embeddings.

        Args:
            x: [N, 40] node features
            edge_index: [2, E] edge connectivity
            batch: [N] batch assignment
            edge_attr: [E, 5] edge features
            chain_idx: [N] chain assignment per node
            esm_emb: [N, esm_dim] per-residue ESM2 embeddings (optional)
                     If None, falls back to v10 behavior.
        """
        # --- Chain embedding (from v10) ---
        if chain_idx is not None:
            chain_idx = chain_idx.clamp(0, self.config['max_chains'] - 1)
            chain_emb = self.chain_embedding(chain_idx)
            x = torch.cat([x, chain_emb], dim=-1)
        else:
            dummy_chain = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            chain_emb = self.chain_embedding(dummy_chain)
            x = torch.cat([x, chain_emb], dim=-1)

        # Encode handcrafted features (48-d → hidden)
        h = self.node_enc(x)

        # Fuse with ESM2 (NEW in v11)
        h = self.esm_fusion(h, esm_emb)

        # Encode edge features
        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=h.device)

        # Dual-conv blocks with gradient checkpointing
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

        # Classification
        if self.use_label_embed:
            return self.classifier(g)
        else:
            return (
                self.classifier['mf'](g),
                self.classifier['bp'](g),
                self.classifier['cc'](g)
            )

    def get_graph_embedding(
        self, x, edge_index, batch, edge_attr=None, chain_idx=None, esm_emb=None
    ) -> torch.Tensor:
        """Get intermediate graph embedding (before classification)."""
        if chain_idx is not None:
            chain_idx = chain_idx.clamp(0, self.config['max_chains'] - 1)
            chain_emb = self.chain_embedding(chain_idx)
            x = torch.cat([x, chain_emb], dim=-1)
        else:
            dummy_chain = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            chain_emb = self.chain_embedding(dummy_chain)
            x = torch.cat([x, chain_emb], dim=-1)

        h = self.node_enc(x)
        h = self.esm_fusion(h, esm_emb)

        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=h.device)

        for block in self.blocks:
            h = block(h, edge_index, e)

        gp = self.gated_pool(h, batch)
        mp = global_mean_pool(h, batch)
        xp = global_max_pool(h, batch)

        return self.pool_fuse(torch.cat([gp, mp, xp], dim=-1))

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        if self.use_label_embed:
            mf_l2 = torch.norm(self.classifier.head_mf.label_emb,d p=2)
            bp_l2 = torch.norm(self.classifier.head_bp.label_emb, p=2)
            cc_l2 = torch.norm(self.classifier.head_cc.label_emb, p=2)
            return (mf_l2 + bp_l2 + cc_l2) / 3.0
        else:
            return torch.tensor(0.0, device=next(self.parameters()).device)

    def get_esm_gate_stats(self) -> Dict[str, float]:
        """Get statistics about ESM2 gate values (for monitoring fusion balance)."""
        gate_net = self.esm_fusion.gate_net
        # Access the linear layer's bias to get an idea of gate prior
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
def create_v11_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 8.0,
    esm_dim: int = V11_ESM2_DIM,
    use_label_embed: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None,
) -> ProteinGNNv11:
    """
    Create v11 model with settings optimized for available VRAM.
    Same base architecture as v10, plus ESM2 gated fusion.
    """
    if vram_gb >= 8.0:
        config = {
            'hidden': 192,
            'n_layers': 4,
            'heads': 6,
            'dropout': 0.2,
            'label_emb_dim': 192
        }
    elif vram_gb >= 6.0:
        config = {
            'hidden': 160,
            'n_layers': 4,
            'heads': 4,
            'dropout': 0.2,
            'label_emb_dim': 160
        }
    else:
        config = {
            'hidden': 128,
            'n_layers': 3,
            'heads': 4,
            'dropout': 0.25,
            'label_emb_dim': 128
        }

    return ProteinGNNv11(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        use_label_embed=use_label_embed,
        label_emb_dim=config['label_emb_dim'],
        chain_emb_dim=V11_CHAIN_EMB_DIM,
        max_chains=V11_MAX_CHAINS,
        esm_dim=esm_dim,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv11) -> Dict[str, int]:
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


if __name__ == '__main__':
    print("Testing ProteinGNNv11 (ESM2-Enhanced Inter-Chain Geometry Aware)...")

    model = create_v11_model(vram_gb=8.0, esm_dim=1280)

    print(f"\nModel configuration:")
    for k, v in model.config.items():
        print(f"  {k}: {v}")

    print(f"\nTotal parameters: {count_parameters(model):,}")

    print("\nParameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        pct = 100.0 * count / count_parameters(model)
        print(f"  {name}: {count:,} ({pct:.1f}%)")

    # Test forward pass WITH ESM2 embeddings
    batch_size = 4
    num_nodes = 100
    num_edges = 500

    x = torch.randn(num_nodes, V11_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V11_EDGE_DIM)
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes // batch_size)
    chain_idx = torch.cat([
        torch.zeros(num_nodes // (batch_size * 2), dtype=torch.long).expand(batch_size, -1).reshape(-1),
        torch.ones(num_nodes // (batch_size * 2), dtype=torch.long).expand(batch_size, -1).reshape(-1),
    ])
    esm_emb = torch.randn(num_nodes, 1280)  # Simulated ESM2 embeddings

    model.eval()

    # Test 1: With ESM2
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr, chain_idx=chain_idx, esm_emb=esm_emb)

    print(f"\nTest 1: Forward pass WITH ESM2 embeddings:")
    print(f"  Input nodes: {num_nodes}")
    print(f"  ESM2 shape:  {esm_emb.shape}")
    print(f"  MF output shape: {mf.shape}")
    print(f"  BP output shape: {bp.shape}")
    print(f"  CC output shape: {cc.shape}")

    # Test 2: Without ESM2 (v10 fallback)
    with torch.no_grad():
        mf2, bp2, cc2 = model(x, edge_index, batch, edge_attr, chain_idx=chain_idx, esm_emb=None)

    print(f"\nTest 2: Forward pass WITHOUT ESM2 (v10 fallback):")
    print(f"  MF output shape: {mf2.shape}")
    print(f"  BP output shape: {bp2.shape}")
    print(f"  CC output shape: {cc2.shape}")

    # Test 3: Get graph embedding
    with torch.no_grad():
        emb = model.get_graph_embedding(x, edge_index, batch, edge_attr, chain_idx, esm_emb)
    print(f"\nTest 3: Graph embedding: {emb.shape}")

    # Test 4: Gate statistics
    stats = model.get_esm_gate_stats()
    print(f"\nTest 4: ESM gate stats: {stats}")

    # Compare with v10 parameter count
    from model_v10 import create_v10_model, count_parameters as count_v10_params
    v10_model = create_v10_model(vram_gb=8.0)
    v10_params = count_v10_params(v10_model)
    v11_params = count_parameters(model)
    delta = v11_params - v10_params
    print(f"\nParameter comparison:")
    print(f"  v10: {v10_params:,}")
    print(f"  v11: {v11_params:,}")
    print(f"  Delta: +{delta:,} (+{100*delta/v10_params:.1f}%)")

    print("\n✓ Model test passed!")
