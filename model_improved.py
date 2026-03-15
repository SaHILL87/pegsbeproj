"""
Improved GNN Model for Protein Function Prediction

Key improvements for handling extreme class imbalance:
1. Asymmetric Loss (ASL) - Better than BCE for multi-label imbalance
2. Bigger prediction heads with skip connections
3. More expressive GNN backbone (GIN + GAT)
4. Proper bias initialization to prevent class collapse
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    SAGEConv, GATConv, GINConv, 
    global_mean_pool, global_max_pool, global_add_pool
)
from typing import Optional, Tuple


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Multi-Label Classification.
    
    Paper: "Asymmetric Loss For Multi-Label Classification" (ICCV 2021)
    
    This loss focuses more on positive samples (rare) and down-weights
    easy negatives (common). Much better than BCE for imbalanced multi-label.
    """
    
    def __init__(
        self, 
        gamma_neg: float = 4.0,  # Focus on hard negatives
        gamma_pos: float = 1.0,  # Slight focus on hard positives
        clip: float = 0.05,      # Probability margin for asymmetric focusing
        disable_torch_grad_focal_loss: bool = False
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [batch_size, num_classes] - raw logits (before sigmoid)
            targets: [batch_size, num_classes] - binary labels
        """
        # Convert logits to probabilities
        probs = torch.sigmoid(logits)
        
        # Asymmetric clipping for negatives
        probs_pos = probs
        probs_neg = probs.clamp(max=1.0 - self.clip)
        
        # Basic BCE terms
        loss_pos = targets * torch.log(probs_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log((1 - probs_neg).clamp(min=1e-8))
        
        # Asymmetric focusing
        if self.disable_torch_grad_focal_loss:
            probs = probs.detach()
        
        pt_pos = probs_pos
        pt_neg = 1 - probs_neg
        
        # Focal weights
        focal_weight_pos = (1 - pt_pos) ** self.gamma_pos
        focal_weight_neg = pt_neg ** self.gamma_neg
        
        # Combine
        loss = -focal_weight_pos * loss_pos - focal_weight_neg * loss_neg
        
        return loss.mean()


class ImprovedPredictionHead(nn.Module):
    """
    Improved prediction head with bigger capacity for multi-label.
    
    Key changes:
    - Bigger hidden dimensions
    - Skip connections for gradient flow
    - Learnable bias initialized to negative (prevents predicting all 1s)
    """
    
    def __init__(
        self, 
        in_channels: int, 
        num_classes: int, 
        dropout: float = 0.3,
        hidden_multiplier: float = 2.0
    ):
        super().__init__()
        
        hidden = int(in_channels * hidden_multiplier)
        
        self.fc1 = nn.Linear(in_channels, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, num_classes)
        
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Linear(in_channels, hidden)
        
        # Initialize output bias to negative value
        # This encourages the model to start by predicting 0s (conservative)
        # rather than random, which is better for sparse multi-label
        nn.init.constant_(self.fc3.bias, -2.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = F.relu(out + identity)  # Skip connection
        out = self.dropout(out)
        
        out = self.fc3(out)
        return out


class GINBlock(nn.Module):
    """Graph Isomorphism Network block - more expressive than SAGE."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        
        # MLP for GIN
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.BatchNorm1d(out_channels),
        )
        
        self.conv = GINConv(self.mlp, train_eps=True)
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv(x, edge_index)
        out = F.relu(out + identity)
        out = self.dropout(out)
        return out


class MultiHeadGATBlock(nn.Module):
    """GAT block with multiple heads for attention."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        heads: int = 4, 
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.conv = GATConv(
            in_channels, 
            out_channels // heads, 
            heads=heads,
            dropout=dropout,
            concat=True
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.elu(out + identity)
        out = self.dropout(out)
        return out


class ImprovedProteinGNN(nn.Module):
    """
    Improved GNN for protein function prediction.
    
    Key improvements:
    1. GIN layers for more expressive message passing
    2. Multi-head attention layers for refinement
    3. Multi-scale pooling (mean + max + attention)
    4. Bigger prediction heads with skip connections
    5. Proper initialization to prevent class collapse
    """
    
    def __init__(
        self,
        node_features: int = 20,
        hidden_channels: int = 256,  # Bigger hidden dim
        num_mf: int = 487,
        num_bp: int = 1941,
        num_cc: int = 320,
        num_layers: int = 4,
        dropout: float = 0.3,
        heads: int = 4
    ):
        super().__init__()
        
        self.node_features = node_features
        self.hidden_channels = hidden_channels
        
        # Input embedding with richer representation
        self.input_embed = nn.Sequential(
            nn.Linear(node_features, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
        )
        
        # GNN backbone: GIN layers + GAT layers
        self.gnn_layers = nn.ModuleList()
        
        # First half: GIN layers for expressive message passing
        for _ in range(num_layers // 2):
            self.gnn_layers.append(GINBlock(hidden_channels, hidden_channels, dropout))
        
        # Second half: GAT layers for attention-based refinement
        for _ in range(num_layers - num_layers // 2):
            self.gnn_layers.append(MultiHeadGATBlock(hidden_channels, hidden_channels, heads, dropout))
        
        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 4),
            nn.Tanh(),
            nn.Linear(hidden_channels // 4, 1)
        )
        
        # Graph-level fusion
        # 3 pooling methods: mean, max, attention-weighted
        self.graph_fusion = nn.Sequential(
            nn.Linear(hidden_channels * 3, hidden_channels * 2),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
        )
        
        # Improved prediction heads
        self.head_mf = ImprovedPredictionHead(hidden_channels, num_mf, dropout)
        self.head_bp = ImprovedPredictionHead(hidden_channels, num_bp, dropout)
        self.head_cc = ImprovedPredictionHead(hidden_channels, num_cc, dropout)
    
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
        
        # GNN layers with residual connections
        for layer in self.gnn_layers:
            x = layer(x, edge_index)
        
        # Multi-scale pooling
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        
        # Attention pooling
        attn_weights = self.attention(x)
        attn_weights = torch.softmax(attn_weights, dim=0)
        x_weighted = x * attn_weights
        x_attn = global_add_pool(x_weighted, batch)
        
        # Fuse all pooling features
        x_graph = torch.cat([x_mean, x_max, x_attn], dim=-1)
        x_graph = self.graph_fusion(x_graph)
        
        # Multi-label predictions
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
        x = self.input_embed(x)
        
        for layer in self.gnn_layers:
            x = layer(x, edge_index)
        
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        
        attn_weights = self.attention(x)
        attn_weights = torch.softmax(attn_weights, dim=0)
        x_weighted = x * attn_weights
        x_attn = global_add_pool(x_weighted, batch)
        
        x_graph = torch.cat([x_mean, x_max, x_attn], dim=-1)
        return self.graph_fusion(x_graph)


def create_improved_model(
    num_mf: int,
    num_bp: int, 
    num_cc: int,
    hidden_channels: int = 256,
    num_layers: int = 4,
    dropout: float = 0.3
) -> nn.Module:
    """Create the improved protein GNN model."""
    return ImprovedProteinGNN(
        node_features=20,
        hidden_channels=hidden_channels,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        num_layers=num_layers,
        dropout=dropout
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test the model
    print("Testing ImprovedProteinGNN...")
    
    model = ImprovedProteinGNN(
        node_features=20,
        hidden_channels=256,
        num_mf=487,
        num_bp=1941,
        num_cc=320,
        num_layers=4
    )
    
    print(f"Parameters: {count_parameters(model):,}")
    
    # Test forward pass
    x = torch.randn(300, 20)
    edge_index = torch.randint(0, 300, (2, 3000))
    batch = torch.zeros(300, dtype=torch.long)
    batch[150:] = 1
    
    mf, bp, cc = model(x, edge_index, batch)
    
    print(f"\nOutput shapes:")
    print(f"  MF: {mf.shape}")
    print(f"  BP: {bp.shape}")
    print(f"  CC: {cc.shape}")
    
    # Test loss
    loss_fn = AsymmetricLoss()
    targets_mf = torch.zeros_like(mf)
    targets_mf[0, 0:5] = 1  # A few positive labels
    
    loss = loss_fn(mf, targets_mf)
    print(f"\nASL Loss: {loss.item():.4f}")
    
    print("\nModel tests passed!")
