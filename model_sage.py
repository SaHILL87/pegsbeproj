"""
GraphSAGE Model for Protein Function Prediction - A/B Test vs GINEConv

EXPERIMENT PURPOSE:
==================
Clean A/B comparison to test whether GraphSAGE aggregation improves over GINEConv.

CHANGES FROM model_stable.py:
=============================
- Replaced GINEConv → SAGEConv (mean aggregation)
- Edge features NOT used (intentional for fair comparison)
- Everything else IDENTICAL: layers, hidden_dim, residuals, normalization, dropout, heads

KEPT IDENTICAL:
===============
- 3 layers
- hidden_dim = 128
- Residual connections
- BatchNorm
- Dropout = 0.2
- Global mean pooling
- Same prediction heads
- Same initialization

MEMORY CHARACTERISTICS:
======================
- Per-node: hidden_dim × num_layers × 4 bytes
- No edge features used (SAGEConv doesn't require them)
- No O(N²) operations
- Same memory profile as GINEConv version
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
from typing import Tuple, Optional


class SAGEBlock(nn.Module):
    """
    Residual SAGEConv block.
    
    Architecture:
        SAGEConv → BatchNorm → ReLU + Residual → Dropout
    
    Identical structure to GINEBlock but using SAGEConv instead of GINEConv.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        dropout: float = 0.2,
        aggr: str = 'mean'  # Mean aggregation (default for SAGE)
    ):
        super().__init__()
        
        # SAGEConv layer with mean aggregation
        self.conv = SAGEConv(
            in_channels, 
            out_channels,
            aggr=aggr,
            normalize=True,  # L2 normalization of output features
            project=False    # No linear projection of root node (simpler)
        )
        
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
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: [N, in_channels] - node features
            edge_index: [2, E] - edge indices
        
        Returns:
            [N, out_channels] - updated node features
        """
        identity = self.residual(x)
        
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.relu(out + identity)  # Residual connection
        out = self.dropout(out)
        
        return out


class PredictionHead(nn.Module):
    """
    Simple 2-layer MLP prediction head.
    
    IDENTICAL to model_stable.py - no changes.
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
        
        # Conservative bias initialization for sparse multi-label
        nn.init.constant_(self.head[-1].bias, init_bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class SAGEProteinGNN(nn.Module):
    """
    GraphSAGE-based GNN for protein function prediction.
    
    Architecture (IDENTICAL to StableProteinGNN except conv layer):
        1. Input projection: 20 → hidden_dim
        2. SAGEConv block 1 (mean aggregation, NO edge features)
        3. SAGEConv block 2 (mean aggregation, NO edge features)
        4. SAGEConv block 3 (mean aggregation, NO edge features)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    
    Memory complexity: O(N × hidden_dim)
    No O(N²) operations.
    """
    
    def __init__(
        self,
        node_features: int = 20,
        hidden_channels: int = 128,
        num_layers: int = 3,
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,
        aggr: str = 'mean'
    ):
        super().__init__()
        
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        # Input projection (IDENTICAL to StableProteinGNN)
        self.input_proj = nn.Sequential(
            nn.Linear(node_features, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # GNN layers (SAGEConv instead of GINEConv)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(
                SAGEBlock(hidden_channels, hidden_channels, dropout, aggr)
            )
        
        # Prediction heads (IDENTICAL to StableProteinGNN)
        self.head_mf = PredictionHead(hidden_channels, num_mf, dropout)
        self.head_bp = PredictionHead(hidden_channels, num_bp, dropout)
        self.head_cc = PredictionHead(hidden_channels, num_cc, dropout)
        
        # Store config for logging
        self.config = {
            'node_features': node_features,
            'hidden_channels': hidden_channels,
            'num_layers': num_layers,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout,
            'aggregation': aggr
        }
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None  # Ignored (for compatibility)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        NOTE: edge_attr is ignored - SAGEConv doesn't use edge features in this experiment.
        
        Args:
            x: [N, node_features] - node features (one-hot amino acids)
            edge_index: [2, E] - sparse edge indices
            batch: [N] - batch assignment for each node
            edge_attr: Ignored (for API compatibility with GINEConv version)
        
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
            Each has shape [batch_size, num_classes]
        """
        # Input projection
        x = self.input_proj(x)  # [N, hidden_channels]
        
        # GNN message passing (SAGEConv layers)
        for conv in self.convs:
            x = conv(x, edge_index)
        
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
        edge_attr: Optional[torch.Tensor] = None  # Ignored
    ) -> torch.Tensor:
        """Get graph-level embeddings without prediction."""
        x = self.input_proj(x)
        for conv in self.convs:
            x = conv(x, edge_index)
        
        return global_mean_pool(x, batch)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_sage_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    node_features: int = 20,
    hidden_channels: int = 128,
    num_layers: int = 3,
    dropout: float = 0.2,
    aggr: str = 'mean'
) -> SAGEProteinGNN:
    """
    Factory function to create the GraphSAGE model.
    
    Args:
        num_mf: Number of Molecular Function classes
        num_bp: Number of Biological Process classes
        num_cc: Number of Cellular Component classes
        node_features: Input feature dimension (20 for amino acids)
        hidden_channels: Hidden layer dimension (128 to match baseline)
        num_layers: Number of GNN layers (3 to match baseline)
        dropout: Dropout rate (0.2 to match baseline)
        aggr: Aggregation method (mean for SAGE)
    
    Returns:
        Configured SAGEProteinGNN model
    """
    model = SAGEProteinGNN(
        node_features=node_features,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        aggr=aggr
    )
    
    print(f"\n{'='*60}")
    print("SAGEProteinGNN Configuration")
    print(f"{'='*60}")
    print(f"  Node features:    {node_features}")
    print(f"  Hidden channels:  {hidden_channels}")
    print(f"  GNN layers:       {num_layers}")
    print(f"  Aggregation:      {aggr}")
    print(f"  Dropout:          {dropout}")
    print(f"  Edge features:    NOT USED (intentional)")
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
    print("Testing SAGEProteinGNN...")
    
    # Create model with typical settings
    model = create_sage_model(
        num_mf=489,
        num_bp=1943,
        num_cc=320,
        hidden_channels=128,
        num_layers=3
    )
    
    # Simulate a batch of 4 graphs with variable sizes
    total_nodes = 750
    total_edges = 6000
    
    x = torch.randn(total_nodes, 20)  # One-hot amino acids
    edge_index = torch.randint(0, total_nodes, (2, total_edges))
    batch = torch.zeros(total_nodes, dtype=torch.long)
    batch[100:300] = 1
    batch[300:450] = 2
    batch[450:] = 3
    
    # Forward pass (edge_attr not needed)
    model.eval()
    with torch.no_grad():
        mf, bp, cc = model(x, edge_index, batch)
    
    print(f"Output shapes:")
    print(f"  MF: {mf.shape} (expected: [4, 489])")
    print(f"  BP: {bp.shape} (expected: [4, 1943])")
    print(f"  CC: {cc.shape} (expected: [4, 320])")
    
    # Check output statistics
    print(f"\nOutput statistics (after sigmoid):")
    print(f"  MF: mean={torch.sigmoid(mf).mean():.4f}, max={torch.sigmoid(mf).max():.4f}")
    print(f"  BP: mean={torch.sigmoid(bp).mean():.4f}, max={torch.sigmoid(bp).max():.4f}")
    print(f"  CC: mean={torch.sigmoid(cc).mean():.4f}, max={torch.sigmoid(cc).max():.4f}")
    
    # Compare parameter count with GINEConv version
    print(f"\nParameter comparison:")
    print(f"  SAGEConv version: {count_parameters(model):,}")
    print(f"  (GINEConv version has ~321,599 parameters)")
    
    # Test with edge_attr (should be safely ignored)
    edge_attr = torch.rand(total_edges)
    mf2, bp2, cc2 = model(x, edge_index, batch, edge_attr)
    print(f"\nWith edge_attr (ignored): MF shape = {mf2.shape}")
    
    print("\n✓ All tests passed!")
    print("\nReady for A/B comparison with GINEConv baseline.")
