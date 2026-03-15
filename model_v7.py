"""
GNN Model for Protein Function Prediction - v7 (Vector Geometric Features)

v7 Enhancement: Vector Geometric Edge Features
==============================================
Building on v6's learnable residue embeddings, v7 adds rich geometric 
information to edge features:

1. Direction vectors (3-dim unit vectors per edge)
2. Local angle statistics (mean/std of angles at each node)

This provides the GNN with explicit geometric awareness while:
- Keeping the same GINEConv backbone
- Maintaining O(N·k) memory complexity
- Avoiding heavy equivariant architectures

EDGE FEATURES (v7):
==================
[0]: Scalar distance (Å) - existing
[1-3]: Unit direction vector (x, y, z) - NEW
[4]: Mean angle with neighbors (normalized) - NEW
[5]: Angle standard deviation (local curvature) - NEW

Total edge_dim input: 6 (vs 1 in v2/v6)
Encoded edge_dim: 32 (same as v2/v6 after encoding)

ABSOLUTE CONSTRAINTS:
====================
❌ NO pretrained embeddings
❌ NO transformers
❌ NO SE(3)-equivariant GNNs
❌ NO change in graph topology
❌ NO contrastive learning
✅ ONLY edge features augmented (node features from v6)

ARCHITECTURE:
=============
AA Index (0-19)
    ↓
nn.Embedding(20, embed_dim)  [learnable, from v6]
    ↓
Linear(embed_dim, hidden_dim)
    ↓
[GINEConv × 3 + Residuals]  (edge_attr now 6-dim input)
    │
    └─── EdgeEncoder: [6-dim raw] → [32-dim encoded]
    ↓
Global Mean Pool
    ↓
MF / BP / CC Heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from typing import Tuple, Optional


# Standard amino acid vocabulary
AMINO_ACIDS = [
    'ALA', 'CYS', 'ASP', 'GLU', 'PHE',
    'GLY', 'HIS', 'ILE', 'LYS', 'LEU',
    'MET', 'ASN', 'PRO', 'GLN', 'ARG',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACIDS = 20

# v7 edge feature dimensions
V7_RAW_EDGE_DIM = 6  # distance + direction(3) + angle_mean + angle_std


class LearnableResidueEmbedding(nn.Module):
    """
    Learnable amino acid embedding layer (from v6).
    """
    
    def __init__(
        self,
        num_amino_acids: int = 20,
        embed_dim: int = 64,
        output_dim: int = 128,
        embedding_dropout: float = 0.1,
        use_projection: bool = True
    ):
        super().__init__()
        
        self.num_amino_acids = num_amino_acids
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        
        # Core embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=num_amino_acids,
            embedding_dim=embed_dim
        )
        
        # Embedding regularization
        self.dropout = nn.Dropout(embedding_dropout)
        
        # Optional projection layer
        self.use_projection = use_projection and (embed_dim != output_dim)
        if self.use_projection:
            self.projection = nn.Linear(embed_dim, output_dim)
        else:
            self.projection = nn.Identity()
        
        # Initialize embeddings
        nn.init.normal_(self.embedding.weight, mean=0, std=0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert amino acid indices to learned embeddings."""
        # Handle both one-hot and index inputs
        if x.dim() == 2 and x.shape[1] == self.num_amino_acids:
            indices = x.argmax(dim=1)
        elif x.dim() == 1 or (x.dim() == 2 and x.shape[1] == 1):
            indices = x.view(-1).long()
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")
        
        embeddings = self.embedding(indices)
        embeddings = self.dropout(embeddings)
        embeddings = self.projection(embeddings)
        
        return embeddings
    
    def get_embedding_matrix(self) -> torch.Tensor:
        """Return the raw embedding matrix for analysis."""
        return self.embedding.weight.detach()
    
    def get_embedding_l2_norm(self) -> torch.Tensor:
        """Compute L2 norm of embedding matrix."""
        return torch.norm(self.embedding.weight, p=2)


class GeometricEdgeEncoder(nn.Module):
    """
    v7 Edge Encoder with Vector Geometric Features.
    
    Encodes 6-dimensional raw edge features into 32-dimensional embeddings:
    - Distance: RBF expansion (like v2/v6)
    - Direction: Direct encoding of unit vector components
    - Angles: Direct encoding of normalized angle statistics
    
    This encoder maintains rotation invariance for distances and angles,
    while direction vectors provide local orientation information.
    """
    
    def __init__(
        self,
        raw_edge_dim: int = 6,
        edge_dim: int = 32,
        num_rbf: int = 16,
        max_distance: float = 10.0
    ):
        super().__init__()
        
        self.raw_edge_dim = raw_edge_dim
        self.edge_dim = edge_dim
        self.num_rbf = num_rbf
        self.max_distance = max_distance
        
        # RBF centers for distance encoding (same as v2/v6)
        self.register_buffer(
            'rbf_centers',
            torch.linspace(0, max_distance, num_rbf)
        )
        self.rbf_width = max_distance / num_rbf
        
        # Feature dimensions after initial encoding:
        # - Distance: num_rbf (16)
        # - Direction: 3 (x, y, z components)
        # - Angles: 2 (mean, std)
        # Total: num_rbf + 3 + 2 = 21
        
        encoded_dim = num_rbf + 3 + 2
        
        # Projection to edge_dim
        self.proj = nn.Sequential(
            nn.Linear(encoded_dim, edge_dim * 2),
            nn.ReLU(),
            nn.Linear(edge_dim * 2, edge_dim),
            nn.LayerNorm(edge_dim)  # Added for stability with geometric features
        )
    
    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        Encode v7 edge features.
        
        Args:
            edge_attr: [E, 6] tensor with columns:
                       [distance, dir_x, dir_y, dir_z, angle_mean, angle_std]
                       
        Returns:
            [E, edge_dim] encoded edge features
        """
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(0)
        
        # Handle legacy v2 graphs with 1D edge features
        if edge_attr.shape[1] == 1:
            # Fall back to distance-only encoding
            return self._encode_distance_only(edge_attr)
        
        # Extract feature components
        distances = edge_attr[:, 0].clamp(0, self.max_distance)  # [E]
        directions = edge_attr[:, 1:4]  # [E, 3]
        angles = edge_attr[:, 4:6]  # [E, 2]
        
        # RBF expansion for distances
        rbf = torch.exp(
            -((distances.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2
        )  # [E, num_rbf]
        
        # Concatenate all features
        # Direction vectors are already normalized to unit length
        # Angles are already normalized to [0, 1]
        combined = torch.cat([
            rbf,        # [E, num_rbf]
            directions, # [E, 3]
            angles      # [E, 2]
        ], dim=-1)  # [E, num_rbf + 5]
        
        # Project to edge_dim
        return self.proj(combined)
    
    def _encode_distance_only(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """Fallback encoding for legacy v2 graphs (distance only)."""
        distances = edge_attr[:, 0].clamp(0, self.max_distance)
        rbf = torch.exp(
            -((distances.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2
        )
        
        # Pad with zeros for missing features
        batch_size = rbf.shape[0]
        padding = torch.zeros(batch_size, 5, device=rbf.device)  # 3 + 2
        combined = torch.cat([rbf, padding], dim=-1)
        
        return self.proj(combined)


class GINEBlock(nn.Module):
    """
    Residual GINEConv block (IDENTICAL to v6/stable).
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
    Prediction head (IDENTICAL to v6/stable).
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


class ProteinGNNv7(nn.Module):
    """
    Protein GNN with Vector Geometric Edge Features (v7).
    
    KEY DIFFERENCES FROM v6:
    - Edge encoder now handles 6-dim geometric features (vs 1-dim distance)
    - Includes direction vectors and angle statistics
    - Same learnable residue embeddings as v6
    
    Architecture (3 layers total, UNCHANGED structure):
        1. Learnable AA Embedding: index → embed_dim → hidden_dim
        2. GINEConv block 1 (with v7 geometric edge features)
        3. GINEConv block 2 (with v7 geometric edge features)
        4. GINEConv block 3 (with v7 geometric edge features)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    """
    
    def __init__(
        self,
        num_amino_acids: int = 20,
        embed_dim: int = 64,
        hidden_channels: int = 128,
        edge_dim: int = 32,           # Output dimension of edge encoder
        raw_edge_dim: int = 6,        # v7: input edge features (distance + direction + angles)
        num_layers: int = 3,
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,
        embedding_dropout: float = 0.1,
        use_edge_features: bool = True,
        use_projection: bool = True
    ):
        super().__init__()
        
        self.num_amino_acids = num_amino_acids
        self.embed_dim = embed_dim
        self.hidden_channels = hidden_channels
        self.raw_edge_dim = raw_edge_dim
        self.use_edge_features = use_edge_features
        
        # =================================================================
        # LEARNABLE RESIDUE EMBEDDINGS (from v6)
        # =================================================================
        self.residue_embedding = LearnableResidueEmbedding(
            num_amino_acids=num_amino_acids,
            embed_dim=embed_dim,
            output_dim=hidden_channels,
            embedding_dropout=embedding_dropout,
            use_projection=use_projection
        )
        
        # Input processing
        self.input_norm = nn.BatchNorm1d(hidden_channels)
        
        # =================================================================
        # v7 GEOMETRIC EDGE ENCODER - THE KEY v7 INNOVATION
        # =================================================================
        if use_edge_features:
            self.edge_encoder = GeometricEdgeEncoder(
                raw_edge_dim=raw_edge_dim,
                edge_dim=edge_dim,
                num_rbf=16,
                max_distance=10.0
            )
        else:
            self.register_buffer('default_edge_attr', torch.zeros(1, edge_dim))
        # =================================================================
        
        # GNN layers (UNCHANGED from v6)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(
                GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
            )
        
        # Prediction heads (UNCHANGED from v6)
        self.head_mf = PredictionHead(hidden_channels, num_mf, dropout)
        self.head_bp = PredictionHead(hidden_channels, num_bp, dropout)
        self.head_cc = PredictionHead(hidden_channels, num_cc, dropout)
        
        # Store config
        self.config = {
            'num_amino_acids': num_amino_acids,
            'embed_dim': embed_dim,
            'hidden_channels': hidden_channels,
            'edge_dim': edge_dim,
            'raw_edge_dim': raw_edge_dim,
            'num_layers': num_layers,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout,
            'embedding_dropout': embedding_dropout,
            'use_projection': use_projection,
            'model_version': 'v7'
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
            x: [N, 20] one-hot amino acids OR [N] amino acid indices
            edge_index: [2, E] sparse edge indices
            batch: [N] batch assignment for each node
            edge_attr: [E, 6] v7 geometric edge features
                       OR [E, 1] legacy distance-only features
        
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
        """
        # =================================================================
        # v7 GEOMETRIC EDGE ENCODING
        # =================================================================
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)
        else:
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        # =================================================================
        
        # Learnable embedding lookup (from v6)
        x = self.residue_embedding(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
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
        
        x = self.residue_embedding(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        for conv in self.convs:
            x = conv(x, edge_index, edge_feat)
        
        return global_mean_pool(x, batch)
    
    def get_learned_embeddings(self) -> torch.Tensor:
        """Return the learned amino acid embedding matrix."""
        return self.residue_embedding.get_embedding_matrix()
    
    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """Compute L2 regularization loss on embeddings."""
        return self.residue_embedding.get_embedding_l2_norm()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_embedding_parameters(model: ProteinGNNv7) -> int:
    """Count parameters in the embedding layer only."""
    return sum(p.numel() for p in model.residue_embedding.parameters() if p.requires_grad)


def count_edge_encoder_parameters(model: ProteinGNNv7) -> int:
    """Count parameters in the edge encoder (v7 geometric)."""
    if hasattr(model, 'edge_encoder'):
        return sum(p.numel() for p in model.edge_encoder.parameters() if p.requires_grad)
    return 0


def create_v7_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    embed_dim: int = 64,
    hidden_channels: int = 128,
    edge_dim: int = 32,
    raw_edge_dim: int = 6,
    num_layers: int = 3,
    dropout: float = 0.2,
    embedding_dropout: float = 0.1
) -> ProteinGNNv7:
    """
    Factory function to create v7 model.
    
    Args:
        num_mf: Number of MF GO terms
        num_bp: Number of BP GO terms
        num_cc: Number of CC GO terms
        embed_dim: Amino acid embedding dimension
        hidden_channels: GNN hidden dimension
        edge_dim: Encoded edge feature dimension
        raw_edge_dim: Raw edge feature dimension (6 for v7)
        num_layers: Number of GNN layers
        dropout: Dropout rate
        embedding_dropout: Dropout for embeddings
        
    Returns:
        ProteinGNNv7 model instance
    """
    model = ProteinGNNv7(
        num_amino_acids=NUM_AMINO_ACIDS,
        embed_dim=embed_dim,
        hidden_channels=hidden_channels,
        edge_dim=edge_dim,
        raw_edge_dim=raw_edge_dim,
        num_layers=num_layers,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        embedding_dropout=embedding_dropout,
        use_edge_features=True,
        use_projection=True
    )
    
    print(f"\n{'='*60}")
    print("v7 MODEL CREATED - Vector Geometric Features")
    print(f"{'='*60}")
    print(f"Total parameters: {count_parameters(model):,}")
    print(f"Embedding parameters: {count_embedding_parameters(model):,}")
    print(f"Edge encoder parameters: {count_edge_encoder_parameters(model):,}")
    print(f"\nNode features: Learnable embeddings ({embed_dim}-dim → {hidden_channels}-dim)")
    print(f"Edge features: {raw_edge_dim}-dim raw → {edge_dim}-dim encoded")
    print(f"  [0]: Distance (RBF expanded)")
    print(f"  [1-3]: Direction vector (x, y, z)")
    print(f"  [4]: Mean angle with neighbors")
    print(f"  [5]: Angle standard deviation")
    print(f"{'='*60}\n")
    
    return model


def analyze_learned_embeddings(model: ProteinGNNv7) -> dict:
    """
    Analyze the learned amino acid embeddings.
    
    Returns dictionary with:
    - Basic statistics (mean, std, norms)
    - Per-amino-acid norms
    - Pairwise similarities
    """
    embeddings = model.get_learned_embeddings()  # [20, embed_dim]
    
    # Basic statistics
    stats = {
        'shape': list(embeddings.shape),
        'mean': float(embeddings.mean()),
        'std': float(embeddings.std()),
        'min': float(embeddings.min()),
        'max': float(embeddings.max()),
        'l2_norm': float(torch.norm(embeddings, p=2))
    }
    
    # Per-amino-acid norms
    aa_norms = {}
    for i, aa in enumerate(AMINO_ACIDS):
        aa_norms[aa] = float(torch.norm(embeddings[i], p=2))
    stats['aa_norms'] = aa_norms
    
    # Pairwise cosine similarities
    normalized = embeddings / (torch.norm(embeddings, dim=1, keepdim=True) + 1e-8)
    similarity_matrix = torch.mm(normalized, normalized.t())
    
    # Find most similar pair
    sim_triu = torch.triu(similarity_matrix, diagonal=1)
    max_idx = sim_triu.argmax()
    i, j = max_idx // 20, max_idx % 20
    stats['most_similar_pair'] = (AMINO_ACIDS[i], AMINO_ACIDS[j], float(sim_triu[i, j]))
    
    # Average off-diagonal similarity (collapse indicator)
    off_diag = sim_triu[sim_triu > 0]
    stats['avg_similarity'] = float(off_diag.mean()) if len(off_diag) > 0 else 0.0
    
    return stats


# Backwards compatibility
EdgeEncoder = GeometricEdgeEncoder
