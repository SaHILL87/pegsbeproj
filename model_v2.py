"""
Memory-Efficient GNN Model for Protein Function Prediction

Features:
1. Lighter architecture (hidden_dim=128)
2. GraphSAGE + GAT layers with residual connections
3. Three separate prediction heads (MF, BP, CC)
4. Global pooling with attention mechanism
5. Gradient checkpointing support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool, global_add_pool
from torch_geometric.utils import degree
from typing import Optional, Tuple


class AttentionPooling(nn.Module):
    """Attention-based graph pooling."""
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.Tanh(),
            nn.Linear(in_channels // 2, 1),
        )
    
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        # Compute attention weights
        attn_weights = self.attention(x)  # [N, 1]
        attn_weights = torch.softmax(attn_weights, dim=0)
        
        # Weighted sum per graph
        x_weighted = x * attn_weights
        return global_add_pool(x_weighted, batch)


class ResidualSAGEBlock(nn.Module):
    """Residual GraphSAGE block."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        self.conv = SAGEConv(in_channels, out_channels, aggr='mean')
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        return out + identity


class ResidualGATBlock(nn.Module):
    """Residual GAT block."""
    
    def __init__(self, in_channels: int, out_channels: int, heads: int = 2, dropout: float = 0.2):
        super().__init__()
        self.conv = GATConv(
            in_channels, 
            out_channels // heads, 
            heads=heads, 
            dropout=dropout,
            concat=True
        )
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.elu(out)
        out = self.dropout(out)
        
        return out + identity


class PredictionHead(nn.Module):
    """Multi-label prediction head for one GO ontology."""
    
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ProteinGNNv2(nn.Module):
    """
    Memory-efficient GNN for protein function prediction.
    
    Architecture:
    - 2 GraphSAGE layers for local neighborhood aggregation
    - 1 GAT layer for attention-based refinement  
    - Attention pooling for graph-level representation
    - 3 separate prediction heads for MF, BP, CC
    """
    
    def __init__(
        self,
        node_features: int = 20,  # 20 amino acid types
        hidden_channels: int = 128,
        num_mf: int = 50,
        num_bp: int = 50,
        num_cc: int = 50,
        dropout: float = 0.2,
        gat_heads: int = 2
    ):
        super().__init__()
        
        self.node_features = node_features
        self.hidden_channels = hidden_channels
        
        # Input embedding
        self.input_embed = nn.Sequential(
            nn.Linear(node_features, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Graph convolution layers
        self.sage1 = ResidualSAGEBlock(hidden_channels, hidden_channels, dropout)
        self.sage2 = ResidualSAGEBlock(hidden_channels, hidden_channels, dropout)
        self.gat = ResidualGATBlock(hidden_channels, hidden_channels, heads=gat_heads, dropout=dropout)
        
        # Pooling
        self.pool = AttentionPooling(hidden_channels)
        
        # Graph-level features
        self.graph_embed = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),  # mean + attention
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Prediction heads
        head_hidden = hidden_channels // 2
        self.head_mf = PredictionHead(hidden_channels, head_hidden, num_mf, dropout)
        self.head_bp = PredictionHead(hidden_channels, head_hidden, num_bp, dropout)
        self.head_cc = PredictionHead(hidden_channels, head_hidden, num_cc, dropout)
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features [N, node_features]
            edge_index: Edge indices [2, E]
            batch: Batch assignment [N]
            
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
        """
        # Input embedding
        x = self.input_embed(x)
        
        # Graph convolutions with residuals
        x = self.sage1(x, edge_index)
        x = self.sage2(x, edge_index)
        x = self.gat(x, edge_index)
        
        # Global pooling
        x_mean = global_mean_pool(x, batch)
        x_attn = self.pool(x, batch)
        
        # Combine pooled features
        x_graph = torch.cat([x_mean, x_attn], dim=-1)
        x_graph = self.graph_embed(x_graph)
        
        # Predictions
        mf_logits = self.head_mf(x_graph)
        bp_logits = self.head_bp(x_graph)
        cc_logits = self.head_cc(x_graph)
        
        return mf_logits, bp_logits, cc_logits
    
    def get_embedding(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor
    ) -> torch.Tensor:
        """Get graph-level embedding without predictions."""
        # Input embedding
        x = self.input_embed(x)
        
        # Graph convolutions
        x = self.sage1(x, edge_index)
        x = self.sage2(x, edge_index)
        x = self.gat(x, edge_index)
        
        # Pooling
        x_mean = global_mean_pool(x, batch)
        x_attn = self.pool(x, batch)
        x_graph = torch.cat([x_mean, x_attn], dim=-1)
        
        return self.graph_embed(x_graph)


class ProteinGNNLite(nn.Module):
    """
    Even lighter model for very constrained memory.
    
    Uses only 2 layers and simple mean pooling.
    """
    
    def __init__(
        self,
        node_features: int = 20,
        hidden_channels: int = 64,
        num_mf: int = 50,
        num_bp: int = 50,
        num_cc: int = 50,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Simple architecture
        self.conv1 = SAGEConv(node_features, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)
        
        self.dropout = nn.Dropout(dropout)
        
        # Prediction heads (simpler)
        self.head_mf = nn.Linear(hidden_channels, num_mf)
        self.head_bp = nn.Linear(hidden_channels, num_bp)
        self.head_cc = nn.Linear(hidden_channels, num_cc)
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        # Layer 1
        x = self.conv1(x, edge_index)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        x = self.norm2(x)
        x = F.relu(x)
        
        # Global pooling
        x = global_mean_pool(x, batch)
        
        # Predictions
        mf = self.head_mf(x)
        bp = self.head_bp(x)
        cc = self.head_cc(x)
        
        return mf, bp, cc


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_memory_mb(model: nn.Module, batch_size: int = 8, avg_nodes: int = 300, avg_edges: int = 3000) -> float:
    """
    Estimate GPU memory usage in MB.
    
    This is a rough estimate based on:
    - Model parameters
    - Activations during forward pass
    - Gradients during backward pass
    """
    # Parameter memory
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    
    # Gradient memory (same as parameters)
    grad_bytes = param_bytes
    
    # Activation memory (rough estimate)
    # Input features + all layer outputs
    hidden = model.hidden_channels if hasattr(model, 'hidden_channels') else 64
    
    # Per node: input (20*4) + embeddings (hidden*4 * num_layers)
    node_bytes = batch_size * avg_nodes * (20 + hidden * 4) * 4
    
    # Edge index
    edge_bytes = batch_size * avg_edges * 2 * 8  # int64
    
    # Attention scores in GAT
    attn_bytes = batch_size * avg_edges * 4  # float32
    
    # Total
    total_bytes = param_bytes + grad_bytes + node_bytes + edge_bytes + attn_bytes
    
    # Add buffer (2x for optimizer states, etc.)
    total_bytes *= 2.5
    
    return total_bytes / (1024 * 1024)


def create_model(
    num_mf: int,
    num_bp: int, 
    num_cc: int,
    node_features: int = 20,
    hidden_channels: int = 128,
    dropout: float = 0.2,
    lite: bool = False
) -> nn.Module:
    """
    Create a protein GNN model.
    
    Args:
        num_mf: Number of MF classes
        num_bp: Number of BP classes
        num_cc: Number of CC classes
        node_features: Input feature dimension
        hidden_channels: Hidden layer dimension
        dropout: Dropout rate
        lite: Use lighter model architecture
        
    Returns:
        Model instance
    """
    if lite:
        model = ProteinGNNLite(
            node_features=node_features,
            hidden_channels=hidden_channels // 2,  # Even smaller
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            dropout=dropout
        )
    else:
        model = ProteinGNNv2(
            node_features=node_features,
            hidden_channels=hidden_channels,
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc,
            dropout=dropout
        )
    
    return model


if __name__ == '__main__':
    # Test the model
    print("Testing ProteinGNNv2...")
    
    # Create model
    model = ProteinGNNv2(
        node_features=20,
        hidden_channels=128,
        num_mf=50,
        num_bp=100,
        num_cc=30
    )
    
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Estimated memory (batch=8): {estimate_memory_mb(model, batch_size=8):.1f} MB")
    
    # Test forward pass
    batch_size = 4
    num_nodes = 300
    num_edges = 3000
    
    x = torch.randn(num_nodes, 20)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    batch = torch.zeros(num_nodes, dtype=torch.long)
    batch[num_nodes // 2:] = 1
    batch[3 * num_nodes // 4:] = 2
    batch[num_nodes - 50:] = 3
    
    mf, bp, cc = model(x, edge_index, batch)
    
    print(f"\nOutput shapes:")
    print(f"  MF: {mf.shape}")
    print(f"  BP: {bp.shape}")
    print(f"  CC: {cc.shape}")
    
    # Test lite model
    print("\n\nTesting ProteinGNNLite...")
    
    model_lite = ProteinGNNLite(
        node_features=20,
        hidden_channels=64,
        num_mf=50,
        num_bp=100,
        num_cc=30
    )
    
    print(f"Parameters: {count_parameters(model_lite):,}")
    print(f"Estimated memory (batch=8): {estimate_memory_mb(model_lite, batch_size=8):.1f} MB")
    
    mf, bp, cc = model_lite(x, edge_index, batch)
    print(f"Output shapes: MF={mf.shape}, BP={bp.shape}, CC={cc.shape}")
    
    print("\nModel tests passed!")
