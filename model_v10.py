"""
GNN Model for Protein Function Prediction - v10 (Inter-Chain Geometry Aware)

v10 is architecturally identical to v9 with ONE addition:
  - Learned chain embedding (8-dim) concatenated to node features

This allows the model to differentiate intra-chain vs inter-chain context
when processing multi-chain merged graphs from pdb_to_pyg_v10.

ONLY CHANGE vs v9:
=================
  Node input:  40-dim features  +  8-dim chain_embedding  =  48-dim
  Node encoder:  Linear(48, hidden)  instead of  Linear(40, hidden)

Everything else is IDENTICAL to v9:
  - Same DualConvBlock (GCN + GATv2)
  - Same GatedAttentionPool + Mean + Max
  - Same LabelEmbeddingHead
  - Same hidden_dim (192), layers (4), heads (6), dropout (0.2)
  - Same gradient checkpointing
  - Same AMP compatibility

Chain Embedding:
  - nn.Embedding(max_chains=64, embedding_dim=8)
  - Each residue gets an 8-dim vector based on its chain assignment
  - Allows model to learn chain-relative representations
  - Concatenated to node features before encoding

8GB VRAM Configuration:
  - Same as v9 but batch_size halved (16 → 8)
  - hidden_dim: 192, GAT heads: 6, layers: 4
  - Gradient checkpointing: ON, AMP: ON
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

# Raw dimensions (same as v9, chain embedding handled in model)
V10_NODE_DIM = 40  # 20 (one-hot) + 8 (physicochemical) + 12 (structural)
V10_EDGE_DIM = 5   # distance + seq_sep + backbone + local + decay

# Chain embedding
V10_CHAIN_EMB_DIM = 8    # Learned chain embedding dimension
V10_MAX_CHAINS = 64      # Maximum chains per PDB structure

# 8GB VRAM defaults (same as v9)
V10_HIDDEN_DIM = 192
V10_LAYERS = 4
V10_HEADS = 6
V10_DROPOUT = 0.2
V10_LABEL_EMB_DIM = 192


# ════════════════════════════════════════════════════════════════
#  Gated Attention Pooling (same as v9)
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
#  Dual Convolution Block (same as v9)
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
#  Label Embedding Head (same as v9)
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
#  Main Model: ProteinGNNv10
# ════════════════════════════════════════════════════════════════
class ProteinGNNv10(nn.Module):
    """
    Protein GNN with Inter-Chain Geometry Awareness.

    ONLY difference from v9:
      - Learned chain embedding (nn.Embedding) concatenated to node features
      - Node encoder input: 40 + 8 = 48 dimensions

    Architecture:
        chain_embedding(chain_idx) → concat with node features (48-d)
        NodeEncoder (48-d → hidden)
        EdgeEncoder (5-d → hidden)
        DualConvBlock × n_layers
        GatedAttentionPool ⊕ Mean ⊕ Max → PoolFusion
        LabelEmbeddingHead → Predictions
    """

    def __init__(
        self,
        node_dim: int = V10_NODE_DIM,
        edge_dim: int = V10_EDGE_DIM,
        hidden: int = V10_HIDDEN_DIM,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        n_layers: int = V10_LAYERS,
        heads: int = V10_HEADS,
        dropout: float = V10_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V10_LABEL_EMB_DIM,
        chain_emb_dim: int = V10_CHAIN_EMB_DIM,
        max_chains: int = V10_MAX_CHAINS,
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
        }

        # --- Chain embedding (v10 addition) ---
        self.chain_embedding = nn.Embedding(max_chains, chain_emb_dim)

        # --- Node encoder (input = 40 + 8 = 48) ---
        enc_input_dim = node_dim + chain_emb_dim
        self.node_enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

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
        chain_idx: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: [N, 40] node features
            edge_index: [2, E] edge connectivity
            batch: [N] batch assignment
            edge_attr: [E, 5] edge features
            chain_idx: [N] chain assignment per node (0, 1, 2, ...)
                       If None, treats all nodes as chain 0.
        """
        # --- Chain embedding (v10 addition) ---
        if chain_idx is not None:
            chain_idx = chain_idx.clamp(0, self.config['max_chains'] - 1)
            chain_emb = self.chain_embedding(chain_idx)  # [N, 8]
            x = torch.cat([x, chain_emb], dim=-1)        # [N, 48]
        else:
            # Fallback: all nodes as chain 0 (backward compat with v9 graphs)
            dummy_chain = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            chain_emb = self.chain_embedding(dummy_chain)
            x = torch.cat([x, chain_emb], dim=-1)

        # Encode node features (48-d → hidden)
        x = self.node_enc(x)

        # Encode edge features
        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=x.device)

        # Dual-conv blocks with gradient checkpointing
        for block in self.blocks:
            if self.training and self.use_gradient_checkpointing and torch.is_grad_enabled():
                x = grad_checkpoint(block, x, edge_index, e, use_reentrant=False)
            else:
                x = block(x, edge_index, e)

        # Triple pooling
        gp = self.gated_pool(x, batch)
        mp = global_mean_pool(x, batch)
        xp = global_max_pool(x, batch)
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
        self, x, edge_index, batch, edge_attr=None, chain_idx=None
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

        x = self.node_enc(x)

        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            e = torch.zeros(edge_index.size(1), self.hidden, device=x.device)

        for block in self.blocks:
            x = block(x, edge_index, e)

        gp = self.gated_pool(x, batch)
        mp = global_mean_pool(x, batch)
        xp = global_max_pool(x, batch)

        return self.pool_fuse(torch.cat([gp, mp, xp], dim=-1))

    def get_embedding_regularization_loss(self) -> torch.Tensor:
        if self.use_label_embed:
            mf_l2 = torch.norm(self.classifier.head_mf.label_emb, p=2)
            bp_l2 = torch.norm(self.classifier.head_bp.label_emb, p=2)
            cc_l2 = torch.norm(self.classifier.head_cc.label_emb, p=2)
            return (mf_l2 + bp_l2 + cc_l2) / 3.0
        else:
            return torch.tensor(0.0, device=next(self.parameters()).device)


# ════════════════════════════════════════════════════════════════
#  Factory Functions
# ════════════════════════════════════════════════════════════════
def create_v10_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 8.0,
    use_label_embed: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None
) -> ProteinGNNv10:
    """
    Create v10 model with settings optimized for available VRAM.
    Same architecture as v9, plus chain embedding.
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

    return ProteinGNNv10(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        use_label_embed=use_label_embed,
        label_emb_dim=config['label_emb_dim'],
        chain_emb_dim=V10_CHAIN_EMB_DIM,
        max_chains=V10_MAX_CHAINS,
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv10) -> Dict[str, int]:
    counts = {}
    counts['chain_embedding'] = sum(
        p.numel() for p in model.chain_embedding.parameters() if p.requires_grad
    )
    counts['node_encoder'] = sum(
        p.numel() for p in model.node_enc.parameters() if p.requires_grad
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
    print("Testing ProteinGNNv10 (Inter-Chain Geometry Aware)...")

    model = create_v10_model(vram_gb=8.0)

    print(f"\nModel configuration:")
    for k, v in model.config.items():
        print(f"  {k}: {v}")

    print(f"\nTotal parameters: {count_parameters(model):,}")

    print("\nParameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        print(f"  {name}: {count:,}")

    # Test forward pass with chain_idx
    batch_size = 4
    num_nodes = 100
    num_edges = 500

    x = torch.randn(num_nodes, V10_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V10_EDGE_DIM)
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes // batch_size)
    # Simulate 2 chains per graph
    chain_idx = torch.cat([
        torch.zeros(num_nodes // (batch_size * 2), dtype=torch.long).expand(batch_size, -1).reshape(-1),
        torch.ones(num_nodes // (batch_size * 2), dtype=torch.long).expand(batch_size, -1).reshape(-1),
    ])

    model.eval()
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr, chain_idx=chain_idx)

    print(f"\nTest forward pass (with chain_idx):")
    print(f"  Input nodes: {num_nodes}")
    print(f"  Input edges: {num_edges}")
    print(f"  Chain idx unique: {chain_idx.unique().tolist()}")
    print(f"  MF output shape: {mf.shape}")
    print(f"  BP output shape: {bp.shape}")
    print(f"  CC output shape: {cc.shape}")

    # Test without chain_idx (backward compat)
    with torch.no_grad():
        mf2, bp2, cc2 = model(x, edge_index, batch, edge_attr, chain_idx=None)
    print(f"\nTest forward pass (without chain_idx — backward compat):")
    print(f"  MF output shape: {mf2.shape}")

    print("\n✓ Model test passed!")
