"""
GNN Model for Protein Function Prediction - v9 (Label-Embedding + Dual-Conv Architecture)

v9 introduces a fundamentally different approach inspired by semantic label embeddings
and dual-convolution blocks, optimized for 8GB VRAM.

KEY INNOVATIONS (vs v8):
========================
1. **Co-occurrence SVD Label Embeddings**
   - Labels initialized from annotation co-occurrence patterns (PPMI + SVD)
   - GO terms that co-occur in the same proteins start with similar vectors
   - Replaces random initialization with semantically meaningful embeddings

2. **Dual Convolution Blocks (GCN + GATv2)**
   - Each layer: GCN (cheap, topology) → GATv2 (expensive, attention with edge features)
   - GCN captures global connectivity patterns
   - GATv2 refines with learned attention weights
   - Residual connections on each block

3. **Triple Pooling with Gated Attention**
   - GatedAttentionPool (learned attention + gating per node)
   - MeanPool (average features)
   - MaxPool (salient features)
   - Fused via MLP for rich graph representation

4. **Label Embedding Head**
   - Projects protein embedding into shared label space
   - Prediction = cosine similarity between protein and label embeddings
   - Learnable temperature and per-class bias

5. **Enhanced Node Features (40-dim)**
   - AA one-hot (20-dim)
   - Physicochemical properties (8-dim): hydropathy, volume, charge, etc.
   - Structural features (12-dim): position, curvature, density, etc.

6. **Enhanced Edge Features (5-dim)**
   - Normalized distance (d/threshold)
   - Sequence separation (|i-j|/n)
   - Backbone indicator (1.0 if |i-j|==1)
   - Local contact (1.0 if |i-j|<=4)
   - Distance decay (exp(-d/5))

ARCHITECTURE DIAGRAM:
====================
  Node features (40-d)         Edge features (5-d)
       │                              │
       ▼                              ▼
  NodeEncoder                    EdgeEncoder
  (Linear→LN→GELU→Drop)         (Linear→GELU)
       │                              │
       └──────────┬───────────────────┘
                  ▼
  ┌────────────────────────────────────────┐
  │         DualConvBlock × n_layers       │
  │  GCN → BN → GELU → GAT → LN → GELU    │
  │  (with residual connections)           │
  └────────────────────────────────────────┘
                  │
                  ▼
  ┌────────────────────────────────────────┐
  │  GatedAttentionPool ⊕ Mean ⊕ Max      │
  │  → PoolFusion (Linear→LN→GELU→Drop)    │
  └────────────────────────────────────────┘
                  │
                  ▼
  ┌────────────────────────────────────────┐
  │       LabelEmbeddingHead               │
  │  protein_emb · label_emb / τ + bias   │
  └────────────────────────────────────────┘
                  │
                  ▼
           Predictions (sigmoid → Fmax)

8GB VRAM Configuration (upgraded from 4GB):
============================================
- hidden_dim: 192 (was 128)
- GAT heads: 6 (was 4)  
- layers: 4 (was 3)
- batch_size: 16 with accum=2 (effective 32)
- label_emb_dim: 192 (matches hidden)
- Gradient checkpointing: ON
- AMP: ON (float16)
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

# Raw dimensions
V9_NODE_DIM = 40  # 20 (one-hot) + 8 (physicochemical) + 12 (structural)
V9_EDGE_DIM = 5   # distance + seq_sep + backbone + local + decay

# 8GB VRAM optimized defaults (upgraded from 4GB)
V9_HIDDEN_DIM = 192      # was 128 for 4GB
V9_LAYERS = 4            # was 3 for 4GB
V9_HEADS = 6             # was 4 for 4GB
V9_DROPOUT = 0.2
V9_LABEL_EMB_DIM = 192   # matches hidden


# ════════════════════════════════════════════════════════════════
#  Gated Attention Pooling
# ════════════════════════════════════════════════════════════════
class GatedAttentionPool(nn.Module):
    """
    Single-head gated attention pooling.
    
    Learns an attention score AND a gate per node.
    The gate controls how much each node contributes to the final representation.
    
    This is much cheaper than multi-head attention pooling while being
    more expressive than simple mean/max pooling.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
    
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, dim] node features
            batch: [N] batch assignment
            
        Returns:
            [B, dim] pooled graph representations
        """
        a = softmax(self.attn(x), batch)  # [N, 1] attention weights
        g = self.gate(x)                   # [N, D] gating values
        return global_add_pool(a * g * x, batch)  # [B, D]


# ════════════════════════════════════════════════════════════════
#  Dual Convolution Block (GCN + GATv2)
# ════════════════════════════════════════════════════════════════
class DualConvBlock(nn.Module):
    """
    One block consisting of:
    1. GCN (cheap, captures topology without edge features)
    2. GATv2 (expensive, uses edge features and attention)
    
    Both have residual connections for stable training.
    Wrappable in gradient checkpointing for VRAM savings.
    """
    def __init__(
        self,
        dim: int,
        heads: int,
        edge_dim: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # GCN branch - topology-aware, no edge features
        self.gcn = GCNConv(dim, dim)
        self.bn = BatchNorm(dim)
        
        # GATv2 branch - attention with edge features
        self.gat = GATv2Conv(
            dim, dim // heads,
            heads=heads,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=edge_dim  # Uses edge features!
        )
        self.ln = LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with residual connections.
        """
        # --- GCN branch (topology, fast) ---
        h = self.gcn(x, edge_index)
        h = self.bn(h)
        h = F.gelu(h)
        
        # --- GATv2 branch (attention + edge features) ---
        h = self.gat(h, edge_index, edge_attr=edge_attr)
        h = self.ln(h)
        h = F.gelu(h)
        h = self.drop(h)
        
        return h + x  # residual


# ════════════════════════════════════════════════════════════════
#  Label Embedding Head
# ════════════════════════════════════════════════════════════════
class LabelEmbeddingHead(nn.Module):
    """
    Maps protein graph representation and GO terms into a shared
    embedding space. Prediction = cosine similarity.
    
    If init_embeddings is provided (from co-occurrence SVD), uses those
    instead of random init. The embeddings remain trainable.
    
    Key innovations:
    - Learnable temperature τ for similarity scaling
    - Per-class bias for threshold adjustment
    - Optional co-occurrence initialized embeddings
    """
    def __init__(
        self,
        in_dim: int,
        n_labels: int,
        emb_dim: int = 192,
        init_embeddings: Optional[np.ndarray] = None
    ):
        super().__init__()
        
        # Project protein representation to label space
        self.proj = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        
        # Label embeddings
        if init_embeddings is not None:
            assert init_embeddings.shape == (n_labels, emb_dim), \
                f"Expected shape ({n_labels}, {emb_dim}), got {init_embeddings.shape}"
            self.label_emb = nn.Parameter(torch.from_numpy(init_embeddings))
        else:
            self.label_emb = nn.Parameter(torch.randn(n_labels, emb_dim) * 0.02)
        
        # Per-class bias (helps with class imbalance)
        self.label_bias = nn.Parameter(torch.zeros(n_labels))
        
        # Learnable temperature
        self.temp = nn.Parameter(torch.tensor(0.07))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_dim] graph representations
            
        Returns:
            [B, n_labels] logits
        """
        # Project and normalize protein embeddings
        p = F.normalize(self.proj(x), dim=-1)
        
        # Normalize label embeddings
        l = F.normalize(self.label_emb, dim=-1)
        
        # Cosine similarity with temperature scaling
        temp = self.temp.abs().clamp(min=0.01)
        
        return torch.matmul(p, l.T) / temp + self.label_bias
    
    def get_label_embeddings(self) -> torch.Tensor:
        """Return normalized label embeddings."""
        return F.normalize(self.label_emb, dim=-1).detach()


# ════════════════════════════════════════════════════════════════
#  Multi-Head Prediction (for MF/BP/CC compatibility)
# ════════════════════════════════════════════════════════════════
class MultiHeadLabelEmbedding(nn.Module):
    """
    Separate label embedding heads for MF, BP, CC.
    
    This maintains compatibility with v8's 3-head architecture
    while using the label embedding approach.
    """
    def __init__(
        self,
        in_dim: int,
        n_mf: int,
        n_bp: int,
        n_cc: int,
        emb_dim: int = 192,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None
    ):
        super().__init__()
        
        self.head_mf = LabelEmbeddingHead(in_dim, n_mf, emb_dim, init_embeddings_mf)
        self.head_bp = LabelEmbeddingHead(in_dim, n_bp, emb_dim, init_embeddings_bp)
        self.head_cc = LabelEmbeddingHead(in_dim, n_cc, emb_dim, init_embeddings_cc)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.head_mf(x), self.head_bp(x), self.head_cc(x)


# ════════════════════════════════════════════════════════════════
#  Main Model: ProteinGNNv9
# ════════════════════════════════════════════════════════════════
class ProteinGNNv9(nn.Module):
    """
    Protein GNN with Dual-Conv + Label-Embedding architecture.
    
    Optimized for 8GB VRAM with:
    - Gradient checkpointing (trades compute for memory)
    - AMP compatibility (float16 forward pass)
    - Efficient triple pooling
    
    Architecture:
        Node Encoder (40-d → hidden)
        Edge Encoder (5-d → hidden)
        DualConvBlock × n_layers (GCN + GATv2 with residuals)
        Triple Pooling (Gated + Mean + Max → fused)
        Label Embedding Head (protein · label similarity)
    """
    
    def __init__(
        self,
        node_dim: int = V9_NODE_DIM,
        edge_dim: int = V9_EDGE_DIM,
        hidden: int = V9_HIDDEN_DIM,
        n_mf: int = 489,      # Molecular Function GO terms
        n_bp: int = 1943,     # Biological Process GO terms  
        n_cc: int = 320,      # Cellular Component GO terms
        n_layers: int = V9_LAYERS,
        heads: int = V9_HEADS,
        dropout: float = V9_DROPOUT,
        use_label_embed: bool = True,
        label_emb_dim: int = V9_LABEL_EMB_DIM,
        init_embeddings_mf: Optional[np.ndarray] = None,
        init_embeddings_bp: Optional[np.ndarray] = None,
        init_embeddings_cc: Optional[np.ndarray] = None,
        use_gradient_checkpointing: bool = True
    ):
        super().__init__()
        
        self.use_label_embed = use_label_embed
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.hidden = hidden
        
        # Store config for checkpointing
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
            'label_emb_dim': label_emb_dim
        }
        
        # --- Node encoder ---
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden),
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
            # Fallback to standard MLP heads
            self.classifier = nn.ModuleDict({
                'mf': self._make_mlp_head(hidden, n_mf, dropout),
                'bp': self._make_mlp_head(hidden, n_bp, dropout),
                'cc': self._make_mlp_head(hidden, n_cc, dropout),
            })
    
    def _make_mlp_head(self, in_dim: int, n_classes: int, dropout: float) -> nn.Module:
        """Create a standard MLP classification head."""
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
        edge_attr: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: [N, node_dim] node features
            edge_index: [2, E] edge connectivity
            batch: [N] batch assignment
            edge_attr: [E, edge_dim] edge features (optional)
            
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
        """
        # Encode node features
        x = self.node_enc(x)
        
        # Encode edge features (if provided)
        if edge_attr is not None:
            e = self.edge_enc(edge_attr)
        else:
            # Create dummy edge features
            e = torch.zeros(edge_index.size(1), self.hidden, device=x.device)
        
        # Apply dual-conv blocks with optional gradient checkpointing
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
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get intermediate graph embedding (before classification heads).
        Useful for analysis and visualization.
        """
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
        """
        Compute L2 regularization on label embeddings.
        Helps prevent embeddings from growing too large.
        """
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
def create_v9_model(
    n_mf: int = 489,
    n_bp: int = 1943,
    n_cc: int = 320,
    vram_gb: float = 8.0,
    use_label_embed: bool = True,
    init_embeddings_mf: Optional[np.ndarray] = None,
    init_embeddings_bp: Optional[np.ndarray] = None,
    init_embeddings_cc: Optional[np.ndarray] = None
) -> ProteinGNNv9:
    """
    Create v9 model with settings optimized for available VRAM.
    
    Args:
        n_mf: Number of MF GO terms
        n_bp: Number of BP GO terms
        n_cc: Number of CC GO terms
        vram_gb: Available VRAM in GB (used to select model size)
        use_label_embed: Whether to use label embedding heads
        init_embeddings_*: Pre-computed label embeddings (from SVD)
        
    Returns:
        Configured ProteinGNNv9 model
    """
    if vram_gb >= 8.0:
        # 8GB configuration (your upgraded GPU)
        config = {
            'hidden': 192,
            'n_layers': 4,
            'heads': 6,
            'dropout': 0.2,
            'label_emb_dim': 192
        }
    elif vram_gb >= 6.0:
        # 6GB configuration
        config = {
            'hidden': 160,
            'n_layers': 4,
            'heads': 4,
            'dropout': 0.2,
            'label_emb_dim': 160
        }
    else:
        # 4GB configuration (original)
        config = {
            'hidden': 128,
            'n_layers': 3,
            'heads': 4,
            'dropout': 0.25,
            'label_emb_dim': 128
        }
    
    return ProteinGNNv9(
        n_mf=n_mf,
        n_bp=n_bp,
        n_cc=n_cc,
        hidden=config['hidden'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        use_label_embed=use_label_embed,
        label_emb_dim=config['label_emb_dim'],
        init_embeddings_mf=init_embeddings_mf,
        init_embeddings_bp=init_embeddings_bp,
        init_embeddings_cc=init_embeddings_cc,
        use_gradient_checkpointing=True
    )


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layer_parameters(model: ProteinGNNv9) -> Dict[str, int]:
    """Detailed parameter count by component."""
    counts = {}
    
    # Node encoder
    counts['node_encoder'] = sum(
        p.numel() for p in model.node_enc.parameters() if p.requires_grad
    )
    
    # Edge encoder
    counts['edge_encoder'] = sum(
        p.numel() for p in model.edge_enc.parameters() if p.requires_grad
    )
    
    # Dual-conv blocks
    counts['dual_conv_blocks'] = sum(
        p.numel() for p in model.blocks.parameters() if p.requires_grad
    )
    
    # Pooling
    counts['gated_pool'] = sum(
        p.numel() for p in model.gated_pool.parameters() if p.requires_grad
    )
    counts['pool_fuse'] = sum(
        p.numel() for p in model.pool_fuse.parameters() if p.requires_grad
    )
    
    # Classifier
    counts['classifier'] = sum(
        p.numel() for p in model.classifier.parameters() if p.requires_grad
    )
    
    return counts


if __name__ == '__main__':
    # Test model creation and forward pass
    print("Testing ProteinGNNv9...")
    
    # Create model for 8GB VRAM
    model = create_v9_model(vram_gb=8.0)
    
    print(f"\nModel configuration:")
    for k, v in model.config.items():
        print(f"  {k}: {v}")
    
    print(f"\nTotal parameters: {count_parameters(model):,}")
    
    print("\nParameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        print(f"  {name}: {count:,}")
    
    # Test forward pass
    batch_size = 4
    num_nodes = 100
    num_edges = 500
    
    x = torch.randn(num_nodes, V9_NODE_DIM)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, V9_EDGE_DIM)
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes // batch_size)
    
    model.eval()
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr)
    
    print(f"\nTest forward pass:")
    print(f"  Input nodes: {num_nodes}")
    print(f"  Input edges: {num_edges}")
    print(f"  MF output shape: {mf.shape}")
    print(f"  BP output shape: {bp.shape}")
    print(f"  CC output shape: {cc.shape}")
    
    print("\n✓ Model test passed!")
