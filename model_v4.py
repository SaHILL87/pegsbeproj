"""
V4 GNN Model for Protein Function Prediction - Enriched Node Features

ONLY DIFFERENCE FROM model_stable.py:
=====================================
- node_features parameter: 28 instead of 20
- Input projection: 28 → hidden_dim instead of 20 → hidden_dim

EVERYTHING ELSE IDENTICAL:
==========================
- Same GINEConv architecture
- Same edge features and encoding
- Same number of layers (3)
- Same prediction heads
- Same pooling strategy
- Same residual connections

This is a clean representation upgrade - NO architectural changes.

Usage:
    from model_v4 import create_v4_model
    model = create_v4_model(num_mf=489, num_bp=1943, num_cc=320)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from typing import Tuple, Optional

# Import components from stable model
from model_stable import EdgeEncoder, GINEBlock, PredictionHead


class V4ProteinGNN(nn.Module):
    """
    GNN for protein function prediction with v4 physicochemical node features.
    
    Architecture (IDENTICAL TO STABLE except input dim):
        1. Input projection: 28 → hidden_dim (CHANGED FROM 20)
        2. GINEConv block 1 (with edge features)
        3. GINEConv block 2 (with edge features)
        4. GINEConv block 3 (with edge features)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    
    Node features (28-dim):
        [0:20]  - One-hot amino acid encoding
        [20]    - Hydrophobicity (normalized)
        [21]    - Charge (normalized)
        [22]    - Polarity (binary)
        [23]    - Molecular weight (normalized)
        [24]    - Aromaticity (binary)
        [25]    - Volume (normalized)
        [26]    - pKa side chain (normalized)
        [27]    - H-bond donors (normalized)
    """
    
    def __init__(
        self,
        node_features: int = 28,  # CHANGED FROM 20
        hidden_channels: int = 128,
        edge_dim: int = 32,
        num_layers: int = 3,
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,
        use_edge_features: bool = True
    ):
        super().__init__()
        
        assert node_features == 28, "V4 model requires 28-dim node features"
        
        self.hidden_channels = hidden_channels
        self.use_edge_features = use_edge_features
        
        # Edge encoder (IDENTICAL TO STABLE)
        if use_edge_features:
            self.edge_encoder = EdgeEncoder(edge_dim=edge_dim)
        else:
            self.register_buffer('default_edge_attr', torch.zeros(1, edge_dim))
            edge_dim = edge_dim
        
        # Input projection (ONLY CHANGE: 28 input instead of 20)
        self.input_proj = nn.Sequential(
            nn.Linear(node_features, hidden_channels),  # 28 → 128
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # GNN layers (IDENTICAL TO STABLE)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(
                GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
            )
        
        # Prediction heads (IDENTICAL TO STABLE)
        self.mf_head = PredictionHead(hidden_channels, num_mf, dropout)
        self.bp_head = PredictionHead(hidden_channels, num_bp, dropout)
        self.cc_head = PredictionHead(hidden_channels, num_cc, dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass (IDENTICAL TO STABLE).
        
        Args:
            x: [N, 28] - node features with physicochemical properties
            edge_index: [2, E] - edge indices
            batch: [N] - batch assignment
            edge_attr: [E, 1] - edge distances (optional)
        
        Returns:
            mf_logits: [batch_size, num_mf]
            bp_logits: [batch_size, num_bp]
            cc_logits: [batch_size, num_cc]
        """
        # Encode edges
        if self.use_edge_features and edge_attr is not None:
            edge_features = self.edge_encoder(edge_attr)  # [E, edge_dim]
        else:
            # Fallback to default edge features
            num_edges = edge_index.shape[1]
            edge_features = self.default_edge_attr.expand(num_edges, -1)
        
        # Input projection
        x = self.input_proj(x)  # [N, 28] → [N, 128]
        
        # GNN layers with residual connections
        for conv in self.convs:
            x = conv(x, edge_index, edge_features)
        
        # Global pooling
        graph_emb = global_mean_pool(x, batch)  # [batch_size, 128]
        
        # Prediction heads
        mf_logits = self.mf_head(graph_emb)
        bp_logits = self.bp_head(graph_emb)
        cc_logits = self.cc_head(graph_emb)
        
        return mf_logits, bp_logits, cc_logits


def create_v4_model(
    num_mf: int = 489,
    num_bp: int = 1943,
    num_cc: int = 320,
    hidden_channels: int = 128,
    num_layers: int = 3,
    dropout: float = 0.2
) -> V4ProteinGNN:
    """
    Factory function for creating v4 model.
    
    All parameters IDENTICAL TO create_stable_model() except node_features.
    """
    return V4ProteinGNN(
        node_features=28,  # V4 feature dimension
        hidden_channels=hidden_channels,
        edge_dim=32,
        num_layers=num_layers,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        use_edge_features=True
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters (IDENTICAL TO STABLE)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_v4_model():
    """Test the v4 model with 28-dim node features."""
    print("Testing V4ProteinGNN...\n")
    
    # Create model
    model = create_v4_model(
        num_mf=489,
        num_bp=1943,
        num_cc=320,
        hidden_channels=128,
        num_layers=3
    )
    
    print("="*70)
    print("V4ProteinGNN Configuration")
    print("="*70)
    print(f"  Node features:    28 (20 one-hot + 8 physicochemical)")
    print(f"  Hidden channels:  128")
    print(f"  GNN layers:       3")
    print(f"  Edge features:    RBF-expanded distances")
    print(f"  MF classes:       489")
    print(f"  BP classes:       1943")
    print(f"  CC classes:       320")
    print(f"  Total parameters: {count_parameters(model):,}")
    print("="*70)
    
    # Test forward pass
    batch_size = 4
    num_nodes = 100
    num_edges = 300
    
    # Create dummy input with 28-dim features
    x = torch.randn(num_nodes, 28)  # V4 feature dimension
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.rand(num_edges, 1) * 10  # Distances
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes // batch_size)
    
    print(f"\nTest inputs:")
    print(f"  Nodes: {x.shape} (expected: [100, 28])")
    print(f"  Edges: {edge_index.shape}")
    print(f"  Edge attr: {edge_attr.shape}")
    print(f"  Batch: {batch.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        mf_logits, bp_logits, cc_logits = model(x, edge_index, batch, edge_attr)
    
    print(f"\nOutputs:")
    print(f"  MF logits: {mf_logits.shape} (expected: [4, 489])")
    print(f"  BP logits: {bp_logits.shape} (expected: [4, 1943])")
    print(f"  CC logits: {cc_logits.shape} (expected: [4, 320])")
    
    # Verify outputs
    assert mf_logits.shape == (batch_size, 489), "MF output shape mismatch"
    assert bp_logits.shape == (batch_size, 1943), "BP output shape mismatch"
    assert cc_logits.shape == (batch_size, 320), "CC output shape mismatch"
    
    print("\n✓ All tests passed!")
    print("✓ Model ready for v4 training")
    
    # Compare parameter count with v2
    print(f"\nParameter comparison:")
    print(f"  V2 (20-dim input): ~321,599 parameters")
    print(f"  V4 (28-dim input): {count_parameters(model):,} parameters")
    print(f"  Difference: +{count_parameters(model) - 321599:,} (due to larger input projection)")


if __name__ == '__main__':
    test_v4_model()
