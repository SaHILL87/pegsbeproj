"""
ProteinGNN Model for GO Term Prediction

Architecture:
- Two GraphSAGE layers with BatchNorm and ReLU for neighborhood aggregation
- One GATConv layer with multi-head attention (heads=4, concat=False) for attention-based feature refinement
- Global pooling: concatenation of global mean and max pooling for protein-level embeddings
- Three separate MLP prediction heads for MF, BP, and CC ontologies

Biological rationale:
- GraphSAGE captures local structural patterns through neighborhood sampling
- GAT allows the model to learn which residue interactions are most important
- Multi-head attention captures different types of structural relationships
- Global pooling aggregates residue-level features to protein-level representation
- Separate heads allow different feature transformations for each ontology
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool, global_max_pool, BatchNorm


class PredictionHead(nn.Module):
    """
    MLP prediction head for multi-label classification.
    
    Takes protein-level embedding and outputs logits for each GO term.
    Uses layer normalization and dropout for regularization.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.3):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
            # No activation - BCEWithLogitsLoss expects raw logits
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ProteinGNN(nn.Module):
    """
    Graph Neural Network for protein function prediction.
    
    Takes protein structure graphs (residues as nodes, contacts as edges)
    and predicts GO terms for three ontologies: MF, BP, CC.
    
    Architecture:
        Input (20-dim one-hot AA) 
        → SAGEConv + BatchNorm + ReLU 
        → SAGEConv + BatchNorm + ReLU
        → GATConv (multi-head attention)
        → Global Pooling (mean || max)
        → Three MLP heads (MF, BP, CC)
    """
    
    def __init__(
        self,
        input_dim: int = 20,          # One-hot amino acid encoding
        hidden_dim: int = 256,         # Hidden layer dimension
        num_mf_classes: int = 489,     # Number of MF GO terms (default from DeepFRI)
        num_bp_classes: int = 1943,    # Number of BP GO terms
        num_cc_classes: int = 320,     # Number of CC GO terms
        num_gat_heads: int = 4,        # Number of attention heads
        dropout: float = 0.3,          # Dropout probability
        edge_dim: int = 2              # Edge features (Cα dist, Cβ dist)
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # GraphSAGE layers for neighborhood aggregation
        # SAGE effectively captures local structural motifs
        self.sage1 = SAGEConv(input_dim, hidden_dim)
        self.bn1 = BatchNorm(hidden_dim)
        
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)
        
        # GAT layer for attention-based message passing
        # Multi-head attention allows learning different structural relationships
        # concat=False means we average the heads instead of concatenating
        self.gat = GATConv(
            hidden_dim, 
            hidden_dim, 
            heads=num_gat_heads, 
            concat=False,  # Average attention heads
            dropout=dropout
        )
        self.bn_gat = BatchNorm(hidden_dim)
        
        # Global pooling output dimension (mean || max concatenation)
        pool_dim = hidden_dim * 2
        
        # Prediction heads for each ontology
        # Each ontology may have different structural determinants, so separate heads
        self.mf_head = PredictionHead(pool_dim, hidden_dim, num_mf_classes, dropout)
        self.bp_head = PredictionHead(pool_dim, hidden_dim, num_bp_classes, dropout)
        self.cc_head = PredictionHead(pool_dim, hidden_dim, num_cc_classes, dropout)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, batch, edge_attr=None):
        """
        Forward pass through the network.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Graph connectivity [2, num_edges]
            batch: Batch assignment vector [num_nodes]
            edge_attr: Edge features [num_edges, edge_dim] (optional)
            
        Returns:
            mf_logits: Logits for MF classification [batch_size, num_mf_classes]
            bp_logits: Logits for BP classification [batch_size, num_bp_classes]
            cc_logits: Logits for CC classification [batch_size, num_cc_classes]
            embedding: Protein-level embedding [batch_size, pool_dim]
        """
        # GraphSAGE layers with residual-like structure
        # Layer 1
        h = self.sage1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        # Layer 2
        h = self.sage2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        # GAT layer for attention-weighted message passing
        h = self.gat(h, edge_index)
        h = self.bn_gat(h)
        h = F.relu(h)
        
        # Global pooling: concatenate mean and max pooling
        # This captures both average and salient features
        h_mean = global_mean_pool(h, batch)  # [batch_size, hidden_dim]
        h_max = global_max_pool(h, batch)    # [batch_size, hidden_dim]
        embedding = torch.cat([h_mean, h_max], dim=1)  # [batch_size, hidden_dim * 2]
        
        # Prediction heads
        mf_logits = self.mf_head(embedding)
        bp_logits = self.bp_head(embedding)
        cc_logits = self.cc_head(embedding)
        
        return mf_logits, bp_logits, cc_logits, embedding
    
    def get_embedding(self, x, edge_index, batch, edge_attr=None):
        """Get protein-level embedding without prediction heads."""
        _, _, _, embedding = self.forward(x, edge_index, batch, edge_attr)
        return embedding


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test the model
    model = ProteinGNN(
        input_dim=20,
        hidden_dim=256,
        num_mf_classes=489,
        num_bp_classes=1943,
        num_cc_classes=320
    )
    
    print(f"Model architecture:")
    print(model)
    print(f"\nTotal trainable parameters: {count_parameters(model):,}")
    
    # Test forward pass with dummy data
    batch_size = 4
    num_nodes = 100
    num_edges = 500
    
    x = torch.randn(num_nodes, 20)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    batch = torch.zeros(num_nodes, dtype=torch.long)
    batch[num_nodes//4:num_nodes//2] = 1
    batch[num_nodes//2:3*num_nodes//4] = 2
    batch[3*num_nodes//4:] = 3
    
    model.eval()
    with torch.no_grad():
        mf_logits, bp_logits, cc_logits, embedding = model(x, edge_index, batch)
    
    print(f"\nOutput shapes:")
    print(f"  MF logits: {mf_logits.shape}")
    print(f"  BP logits: {bp_logits.shape}")
    print(f"  CC logits: {cc_logits.shape}")
    print(f"  Embedding: {embedding.shape}")
