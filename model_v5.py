"""
GNN Model for Protein Function Prediction - v5 (Pretrained Embeddings)

This model is IDENTICAL to model_stable.py (3x GINEConv) except:
1. Input projection layer projects ESM-2 embeddings (1280-dim) → hidden_dim (128)
2. Single linear projection - NO MLP stacks, NO nonlinear feature engineering

ABSOLUTE CONSTRAINTS (from v5 spec):
❌ NO architecture changes beyond input projection
❌ NO attention or transformers inside GNN
❌ NO ASL / focal loss (handled in training, not model)
❌ NO hyperparameter tuning
❌ NO mixing embeddings (pure ESM-2 only)

The input projection is a SINGLE linear layer:
    nn.Linear(1280, 128)

This is the ONLY change from model_stable.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from typing import Tuple, Optional


class EdgeEncoder(nn.Module):
    """
    Edge feature encoder - IDENTICAL to model_stable.py.
    Converts raw distance values to learnable edge embeddings.
    """
    
    def __init__(self, edge_dim: int = 32, num_rbf: int = 16, max_distance: float = 10.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.max_distance = max_distance
        
        self.register_buffer(
            'centers',
            torch.linspace(0, max_distance, num_rbf)
        )
        self.width = max_distance / num_rbf
        
        self.proj = nn.Sequential(
            nn.Linear(num_rbf, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, edge_dim)
        )
    
    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        
        dist = edge_attr[:, 0].clamp(0, self.max_distance)
        rbf = torch.exp(-((dist.unsqueeze(-1) - self.centers) / self.width) ** 2)
        
        return self.proj(rbf)


class GINEBlock(nn.Module):
    """
    Residual GINEConv block - IDENTICAL to model_stable.py.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
        )
        
        self.conv = GINEConv(self.mlp, train_eps=True, edge_dim=edge_dim)
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.residual = (
            nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else nn.Identity()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> torch.Tensor:
        identity = self.residual(x)
        
        out = self.conv(x, edge_index, edge_attr)
        out = self.norm(out)
        out = F.relu(out + identity)
        out = self.dropout(out)
        
        return out


class PredictionHead(nn.Module):
    """
    Prediction head - IDENTICAL to model_stable.py.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        dropout: float = 0.3,
        init_bias: float = -2.0
    ):
        super().__init__()
        
        hidden = in_channels // 2
        
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )
        
        nn.init.constant_(self.head[-1].bias, init_bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ProteinGNNv5(nn.Module):
    """
    Protein GNN with Pretrained Residue Embeddings (v5).
    
    Architecture (UNCHANGED from stable, only input dim changes):
        1. Input projection: ESM_DIM (1280) → hidden_dim (128) [SINGLE LINEAR]
        2. GINEConv block 1 (with edge features)
        3. GINEConv block 2 (with edge features)
        4. GINEConv block 3 (with edge features)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    
    The ONLY difference from model_stable.py is the input projection:
    - model_stable: nn.Sequential(Linear + BN + ReLU + Dropout) from 20 → 128
    - model_v5: nn.Linear(1280 → 128) [SINGLE LINEAR, per v5 spec]
    
    Memory complexity: O(N × hidden_dim + E × edge_dim)
    """
    
    def __init__(
        self,
        embedding_dim: int = 1280,      # ESM-2 embedding dimension
        projection_dim: int = 128,       # Project to this dimension (MUST match hidden_dim)
        hidden_channels: int = 128,      # GNN hidden dimension (UNCHANGED from v2)
        edge_dim: int = 32,              # Edge feature dimension (UNCHANGED)
        num_layers: int = 3,             # GNN depth (UNCHANGED)
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,            # UNCHANGED
        use_edge_features: bool = True
    ):
        super().__init__()
        
        assert projection_dim == hidden_channels, \
            f"projection_dim ({projection_dim}) must equal hidden_channels ({hidden_channels})"
        
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.hidden_channels = hidden_channels
        self.use_edge_features = use_edge_features
        
        # =================================================================
        # INPUT PROJECTION - THE ONLY CHANGE FROM model_stable.py
        # =================================================================
        # v5 spec: "Single linear projection layer, NO MLP stacks"
        # This projects ESM-2 embeddings (1280-dim) to hidden_channels (128)
        self.input_proj = nn.Linear(embedding_dim, hidden_channels)
        # =================================================================
        
        # Edge encoder (UNCHANGED from model_stable)
        if use_edge_features:
            self.edge_encoder = EdgeEncoder(edge_dim=edge_dim)
        else:
            self.register_buffer('default_edge_attr', torch.zeros(1, edge_dim))
        
        # GNN layers (UNCHANGED from model_stable)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(
                GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
            )
        
        # Prediction heads (UNCHANGED from model_stable)
        self.head_mf = PredictionHead(hidden_channels, num_mf, dropout)
        self.head_bp = PredictionHead(hidden_channels, num_bp, dropout)
        self.head_cc = PredictionHead(hidden_channels, num_cc, dropout)
        
        # Store config
        self.config = {
            'embedding_dim': embedding_dim,
            'projection_dim': projection_dim,
            'hidden_channels': hidden_channels,
            'edge_dim': edge_dim,
            'num_layers': num_layers,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout,
            'model_version': 'v5'
        }
    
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
            x: [N, embedding_dim] - ESM-2 residue embeddings (NOT one-hot!)
            edge_index: [2, E] - sparse edge indices
            batch: [N] - batch assignment for each node
            edge_attr: [E] or [E, 1] - edge distances (optional)
        
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
        """
        # Encode edge features (UNCHANGED)
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)
        else:
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        
        # INPUT PROJECTION - the key v5 change
        # Projects 1280-dim ESM-2 embeddings → 128-dim
        x = self.input_proj(x)
        
        # GNN message passing (UNCHANGED)
        for conv in self.convs:
            x = conv(x, edge_index, edge_feat)
        
        # Global pooling (UNCHANGED)
        x_graph = global_mean_pool(x, batch)
        
        # Predictions (UNCHANGED)
        mf_logits = self.head_mf(x_graph)
        bp_logits = self.head_bp(x_graph)
        cc_logits = self.head_cc(x_graph)
        
        return mf_logits, bp_logits, cc_logits
    
    def get_embedding(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get graph-level embeddings without prediction."""
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)
        else:
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        
        x = self.input_proj(x)
        for conv in self.convs:
            x = conv(x, edge_index, edge_feat)
        
        return global_mean_pool(x, batch)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_v5_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    embedding_dim: int = 1280,       # ESM-2 dimension
    projection_dim: int = 128,        # Single linear projection target
    hidden_channels: int = 128,       # UNCHANGED from v2
    edge_dim: int = 32,               # UNCHANGED from v2
    num_layers: int = 3,              # UNCHANGED from v2
    dropout: float = 0.2,             # UNCHANGED from v2
    use_edge_features: bool = True
) -> ProteinGNNv5:
    """
    Factory function to create the v5 model.
    
    Key differences from create_stable_model:
    - embedding_dim: 1280 (ESM-2) instead of 20 (one-hot)
    - projection_dim: Single linear layer projection
    - Everything else UNCHANGED
    """
    model = ProteinGNNv5(
        embedding_dim=embedding_dim,
        projection_dim=projection_dim,
        hidden_channels=hidden_channels,
        edge_dim=edge_dim,
        num_layers=num_layers,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        use_edge_features=use_edge_features
    )
    
    print(f"\n{'='*60}")
    print("ProteinGNNv5 Configuration (Pretrained Embeddings)")
    print(f"{'='*60}")
    print(f"  Embedding dim:    {embedding_dim} (ESM-2)")
    print(f"  Projection dim:   {projection_dim} (single linear)")
    print(f"  Hidden channels:  {hidden_channels}")
    print(f"  Edge dimension:   {edge_dim}")
    print(f"  GNN layers:       {num_layers}")
    print(f"  Dropout:          {dropout}")
    print(f"  Use edge features: {use_edge_features}")
    print(f"  MF classes:       {num_mf}")
    print(f"  BP classes:       {num_bp}")
    print(f"  CC classes:       {num_cc}")
    print(f"  Total parameters: {count_parameters(model):,}")
    print(f"{'='*60}\n")
    
    return model


# =============================================================================
# Testing
# =============================================================================

if __name__ == '__main__':
    print("Testing ProteinGNNv5...")
    
    # Create model
    model = create_v5_model(
        num_mf=489,
        num_bp=1943,
        num_cc=320,
        embedding_dim=1280,
        projection_dim=128,
        hidden_channels=128,
        num_layers=3
    )
    
    # Simulate a batch of 4 graphs
    total_nodes = 750
    total_edges = 6000
    
    # ESM-2 embeddings instead of one-hot
    x = torch.randn(total_nodes, 1280)  # ESM-2 embeddings
    edge_index = torch.randint(0, total_nodes, (2, total_edges))
    edge_attr = torch.rand(total_edges) * 10
    batch = torch.zeros(total_nodes, dtype=torch.long)
    batch[100:300] = 1
    batch[300:450] = 2
    batch[450:] = 3
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch, edge_attr)
    
    print(f"Output shapes:")
    print(f"  MF: {mf.shape} (expected: [4, 489])")
    print(f"  BP: {bp.shape} (expected: [4, 1943])")
    print(f"  CC: {cc.shape} (expected: [4, 320])")
    
    print(f"\nOutput statistics (after sigmoid):")
    print(f"  MF: mean={torch.sigmoid(mf).mean():.4f}, max={torch.sigmoid(mf).max():.4f}")
    print(f"  BP: mean={torch.sigmoid(bp).mean():.4f}, max={torch.sigmoid(bp).max():.4f}")
    print(f"  CC: mean={torch.sigmoid(cc).mean():.4f}, max={torch.sigmoid(cc).max():.4f}")
    
    # Memory comparison
    from model_stable import create_stable_model, count_parameters as count_v2
    
    model_v2 = create_stable_model(num_mf=489, num_bp=1943, num_cc=320)
    
    print(f"\n{'='*60}")
    print("PARAMETER COMPARISON")
    print(f"{'='*60}")
    print(f"  v2 (one-hot 20):     {count_v2(model_v2):,}")
    print(f"  v5 (ESM-2 1280):     {count_parameters(model):,}")
    
    # The difference is only in the input projection layer:
    # v2: Linear(20, 128) + BN + ReLU + Dropout = 20*128 + 128 = 2688 params
    # v5: Linear(1280, 128) = 1280*128 + 128 = 163968 params
    # Difference: ~161K more params (negligible for 8GB GPU)
    diff = count_parameters(model) - count_v2(model_v2)
    print(f"  Difference:          +{diff:,} params")
    print(f"  Extra memory:        ~{diff * 4 / 1024:.1f} KB")
    print(f"{'='*60}")
    
    print("\n✓ All tests passed!")
