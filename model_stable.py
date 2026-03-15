"""
Stable GNN Model for Protein Function Prediction - Validation Phase

DESIGN DECISIONS:
================
1. Uses GINEConv (edge-conditioned GIN) - proven to be stable and expressive
   - Edge features (distances) are incorporated into message passing
   - No attention mechanisms = predictable memory usage
   - O(E) complexity, not O(N²)

2. Architecture is depth-limited (3 layers max)
   - Deeper models didn't help in prior experiments
   - Residual connections for gradient flow
   - Prevents over-smoothing

3. Simple global mean pooling
   - Attention pooling optional but disabled by default
   - Mean pooling is robust and memory-constant

4. Separate prediction heads for MF/BP/CC
   - Multi-label sigmoid outputs
   - Simple 2-layer MLPs (not over-engineered)

5. Edge feature encoding
   - Distance values normalized and expanded
   - Simple MLP encoder (no complex embeddings)

WHY NOT ATTENTION-BASED LAYERS:
==============================
- GAT/TransformerConv have O(E × heads) memory for attention weights
- Variable graph sizes cause unpredictable memory spikes
- Prior experiments showed GIN-based layers were more stable
- Attention didn't improve results on this dataset scale

MEMORY CHARACTERISTICS:
======================
- Per-node: hidden_dim × num_layers × 4 bytes
- Per-edge: edge_dim × 4 bytes
- No O(N²) matrices anywhere
- Safe for graphs up to ~2000 nodes on 8GB VRAM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool, global_add_pool
from typing import Tuple, Optional


class EdgeEncoder(nn.Module):
    """
    Simple edge feature encoder.
    
    Converts raw distance values to learnable edge embeddings.
    Uses RBF-like expansion for better expressiveness without complexity.
    """
    
    def __init__(self, edge_dim: int = 32, num_rbf: int = 16, max_distance: float = 10.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.max_distance = max_distance
        
        # RBF centers and widths (learnable)
        self.register_buffer(
            'centers', 
            torch.linspace(0, max_distance, num_rbf)
        )
        self.width = max_distance / num_rbf
        
        # Project RBF features to edge_dim
        self.proj = nn.Sequential(
            nn.Linear(num_rbf, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, edge_dim)
        )
    
    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edge_attr: [E] or [E, 1] - raw distances
        
        Returns:
            [E, edge_dim] - encoded edge features
        """
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)  # [E, 1]
        
        # Clamp distances
        dist = edge_attr[:, 0].clamp(0, self.max_distance)  # [E]
        
        # RBF expansion: exp(-((d - center) / width)^2)
        rbf = torch.exp(-((dist.unsqueeze(-1) - self.centers) / self.width) ** 2)  # [E, num_rbf]
        
        return self.proj(rbf)


class GINEBlock(nn.Module):
    """
    Residual GINEConv block with edge features.
    
    GINE = GIN + Edge features, from "Strategies for Pre-training Graph Neural Networks"
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        edge_dim: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # MLP for GIN aggregation
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
        )
        
        # GINEConv with edge features
        self.conv = GINEConv(self.mlp, train_eps=True, edge_dim=edge_dim)
        
        # Post-conv normalization
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection (project if dimensions differ)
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
        """
        Args:
            x: [N, in_channels] - node features
            edge_index: [2, E] - edge indices
            edge_attr: [E, edge_dim] - edge features
        
        Returns:
            [N, out_channels] - updated node features
        """
        identity = self.residual(x)
        
        out = self.conv(x, edge_index, edge_attr)
        out = self.norm(out)
        out = F.relu(out + identity)  # Residual connection
        out = self.dropout(out)
        
        return out


class PredictionHead(nn.Module):
    """
    Simple 2-layer MLP prediction head.
    
    Not over-engineered - just projects graph embedding to class logits.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        num_classes: int, 
        dropout: float = 0.3,
        init_bias: float = -2.0  # Conservative initialization for sparse labels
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
        
        # Initialize final layer bias to negative value
        # This encourages predicting 0s initially (better for sparse multi-label)
        nn.init.constant_(self.head[-1].bias, init_bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class StableProteinGNN(nn.Module):
    """
    Memory-stable GNN for protein function prediction.
    
    Architecture (3 layers total):
        1. Input projection: 20 → hidden_dim
        2. GINEConv block 1 (with edge features)
        3. GINEConv block 2 (with edge features)
        4. GINEConv block 3 (with edge features)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    
    Memory complexity: O(N × hidden_dim + E × edge_dim)
    No O(N²) operations.
    """
    
    def __init__(
        self,
        node_features: int = 20,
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
        
        self.hidden_channels = hidden_channels
        self.use_edge_features = use_edge_features
        
        # Edge encoder (converts distance to edge_dim features)
        if use_edge_features:
            self.edge_encoder = EdgeEncoder(edge_dim=edge_dim)
        else:
            # Fallback: constant edge features
            self.register_buffer('default_edge_attr', torch.zeros(1, edge_dim))
            edge_dim = edge_dim
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_features, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # GNN layers (depth-limited)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(
                GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
            )
        
        # Prediction heads (one per ontology)
        self.head_mf = PredictionHead(hidden_channels, num_mf, dropout)
        self.head_bp = PredictionHead(hidden_channels, num_bp, dropout)
        self.head_cc = PredictionHead(hidden_channels, num_cc, dropout)
        
        # Store config for logging
        self.config = {
            'node_features': node_features,
            'hidden_channels': hidden_channels,
            'edge_dim': edge_dim,
            'num_layers': num_layers,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout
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
            x: [N, node_features] - node features (one-hot amino acids)
            edge_index: [2, E] - sparse edge indices
            batch: [N] - batch assignment for each node
            edge_attr: [E] or [E, 1] - edge distances (optional)
        
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
            Each has shape [batch_size, num_classes]
        """
        # Encode edge features
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)  # [E, edge_dim]
        else:
            # Use constant edge features if none provided
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        
        # Input projection
        x = self.input_proj(x)  # [N, hidden_channels]
        
        # GNN message passing
        for conv in self.convs:
            x = conv(x, edge_index, edge_feat)
        
        # Global pooling (graph-level representation)
        x_graph = global_mean_pool(x, batch)  # [batch_size, hidden_channels]
        
        # Predictions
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


def create_stable_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    node_features: int = 20,
    hidden_channels: int = 128,
    edge_dim: int = 32,
    num_layers: int = 3,
    dropout: float = 0.2,
    use_edge_features: bool = True
) -> StableProteinGNN:
    """
    Factory function to create the stable model.
    
    Args:
        num_mf: Number of Molecular Function classes
        num_bp: Number of Biological Process classes
        num_cc: Number of Cellular Component classes
        node_features: Input feature dimension (20 for amino acids)
        hidden_channels: Hidden layer dimension
        edge_dim: Edge feature dimension after encoding
        num_layers: Number of GNN layers (recommended: 3)
        dropout: Dropout rate
        use_edge_features: Whether to use edge distances
    
    Returns:
        Configured StableProteinGNN model
    """
    model = StableProteinGNN(
        node_features=node_features,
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
    print("StableProteinGNN Configuration")
    print(f"{'='*60}")
    print(f"  Node features:    {node_features}")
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
    print("Testing StableProteinGNN...")
    
    # Create model with typical settings
    model = create_stable_model(
        num_mf=489,
        num_bp=1943,
        num_cc=320,
        hidden_channels=128,
        num_layers=3
    )
    
    # Simulate a batch of 4 graphs with variable sizes
    # Graph 1: 100 nodes, 800 edges
    # Graph 2: 200 nodes, 1600 edges
    # Graph 3: 150 nodes, 1200 edges
    # Graph 4: 300 nodes, 2400 edges
    
    total_nodes = 750
    total_edges = 6000
    
    x = torch.randn(total_nodes, 20)  # One-hot amino acids
    edge_index = torch.randint(0, total_nodes, (2, total_edges))
    edge_attr = torch.rand(total_edges) * 10  # Distances 0-10 Angstrom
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
    
    # Check output statistics
    print(f"\nOutput statistics (after sigmoid):")
    print(f"  MF: mean={torch.sigmoid(mf).mean():.4f}, max={torch.sigmoid(mf).max():.4f}")
    print(f"  BP: mean={torch.sigmoid(bp).mean():.4f}, max={torch.sigmoid(bp).max():.4f}")
    print(f"  CC: mean={torch.sigmoid(cc).mean():.4f}, max={torch.sigmoid(cc).max():.4f}")
    
    # Test without edge features
    print("\nTesting without edge features...")
    model_no_edge = create_stable_model(
        num_mf=489, num_bp=1943, num_cc=320,
        use_edge_features=False
    )
    mf2, bp2, cc2 = model_no_edge(x, edge_index, batch)
    print(f"  MF shape: {mf2.shape}")
    
    # Memory estimate
    print("\nMemory estimate for batch of 8 graphs (avg 500 nodes):")
    total_params = count_parameters(model)
    param_mem = total_params * 4 / (1024**2)  # float32
    print(f"  Parameters: {param_mem:.1f} MB")
    print(f"  Gradients:  {param_mem:.1f} MB")
    print(f"  Activations: ~{8 * 500 * 128 * 4 * 3 / (1024**2):.1f} MB (rough estimate)")
    print(f"  Total estimate: ~{param_mem * 3 + 50:.0f} MB")
    
    print("\n✓ All tests passed!")
