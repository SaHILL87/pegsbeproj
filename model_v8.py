"""
GNN Model for Protein Function Prediction - v8 (Controlled GAT Ablation)

v8 Experiment: Hybrid GINE → GAT → GINE Architecture
=====================================================
This is a CONTROLLED ABLATION to test whether attention-based message passing
provides additional benefit on top of explicit geometric edge features.

SINGLE MODIFICATION FROM v7:
- Replace ONLY the middle layer (layer 2) with GATConv
- Layer 1: GINEConv (geometry-driven aggregation)
- Layer 2: GATConv (attention-based reweighting)  ← ONLY CHANGE
- Layer 3: GINEConv (geometry-driven aggregation)

GAT CONFIGURATION (STRICT):
- Heads: 4 (to match 128 hidden dim)
- Output dimension per head: 32 (4 × 32 = 128 total)
- Attention type: Standard GAT (NO edge-aware attention)
- Dropout: Same as v7 (0.2)

RATIONALE:
- Preserve geometry-driven aggregation in layers 1 & 3
- Let attention act only as a reweighting mechanism in layer 2
- Avoid overpowering attention by limiting to single middle layer
- Test if learned attention improves upon explicit geometric features

ABSOLUTE CONSTRAINTS:
====================
❌ NO graph construction changes
❌ NO removal of geometry features
❌ NO depth increase (still 3 layers)
❌ NO transformers or hierarchical models
❌ NO hyperparameter tuning
❌ NO edge-conditioned attention in GAT
❌ NO hidden size increase
✅ ONLY middle layer replacement (GINEConv → GATConv)

ARCHITECTURE COMPARISON:
========================
v7:  GINEConv → GINEConv → GINEConv
v8:  GINEConv → GATConv  → GINEConv  ← HYBRID
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, GATConv, global_mean_pool
from typing import Tuple, Optional


# Standard amino acid vocabulary (same as v7)
AMINO_ACIDS = [
    'ALA', 'CYS', 'ASP', 'GLU', 'PHE',
    'GLY', 'HIS', 'ILE', 'LYS', 'LEU',
    'MET', 'ASN', 'PRO', 'GLN', 'ARG',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACIDS = 20

# Edge feature dimensions (same as v7)
V8_RAW_EDGE_DIM = 6  # distance + direction(3) + angle_mean + angle_std

# v8-specific: GAT configuration
V8_GAT_HEADS = 4
V8_GAT_OUT_PER_HEAD = 32  # 4 × 32 = 128 total


class LearnableResidueEmbedding(nn.Module):
    """
    Learnable amino acid embedding layer (IDENTICAL to v7).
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
        
        # Optional projection to match hidden dimension
        self.use_projection = use_projection
        if use_projection:
            self.projection = nn.Sequential(
                nn.Linear(embed_dim, output_dim),
                nn.LayerNorm(output_dim)
            )
        
        # Initialize embeddings
        self._init_embeddings()
    
    def _init_embeddings(self):
        """Initialize embeddings with scaled normal distribution."""
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for embedding lookup.
        
        Args:
            x: [N, 20] one-hot OR [N] indices
            
        Returns:
            [N, output_dim] embeddings
        """
        if x.dim() == 2 and x.shape[1] == self.num_amino_acids:
            indices = x.argmax(dim=1)
        else:
            indices = x.long()
        
        embedded = self.embedding(indices)
        embedded = self.dropout(embedded)
        
        if self.use_projection:
            embedded = self.projection(embedded)
        
        return embedded
    
    def get_embedding_matrix(self) -> torch.Tensor:
        """Return raw embedding weight matrix."""
        return self.embedding.weight.data.clone()
    
    def get_embedding_l2_norm(self) -> torch.Tensor:
        """Compute L2 norm of embeddings."""
        return torch.norm(self.embedding.weight, p=2)


class GeometricEdgeEncoder(nn.Module):
    """
    Encodes v7 geometric edge features (IDENTICAL to v7).
    
    Input: [E, 6] raw geometric features
    Output: [E, edge_dim] encoded features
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
        
        # RBF centers for distance encoding
        centers = torch.linspace(0, max_distance, num_rbf)
        self.register_buffer('rbf_centers', centers)
        self.rbf_gamma = 0.5 * (max_distance / num_rbf) ** 2
        
        # Combined feature dimension: RBF(16) + direction(3) + angles(2) = 21
        combined_dim = num_rbf + 3 + 2  # 21
        
        # MLP to encode combined features
        self.encoder = nn.Sequential(
            nn.Linear(combined_dim, edge_dim),
            nn.LayerNorm(edge_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(edge_dim, edge_dim)
        )
    
    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        Encode geometric edge features.
        
        Args:
            edge_attr: [E, 6] - [distance, dir_x, dir_y, dir_z, angle_mean, angle_std]
            
        Returns:
            [E, edge_dim] encoded edge features
        """
        # Handle legacy 1-dim edge features
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        
        if edge_attr.shape[1] == 1:
            # Legacy: only distance provided
            distances = edge_attr[:, 0]
            direction = torch.zeros(edge_attr.shape[0], 3, device=edge_attr.device)
            angles = torch.zeros(edge_attr.shape[0], 2, device=edge_attr.device)
        else:
            distances = edge_attr[:, 0]
            direction = edge_attr[:, 1:4]
            angles = edge_attr[:, 4:6]
        
        # RBF expansion of distances
        dist_expanded = distances.unsqueeze(-1)
        rbf = torch.exp(-self.rbf_gamma * (dist_expanded - self.rbf_centers) ** 2)
        
        # Concatenate all features
        combined = torch.cat([rbf, direction, angles], dim=-1)
        
        # Encode
        return self.encoder(combined)


class GINEBlock(nn.Module):
    """
    Residual GINEConv block (IDENTICAL to v7).
    Used for layers 1 and 3 in v8 hybrid architecture.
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


class GATBlock(nn.Module):
    """
    GAT block for the middle layer (v8 MODIFICATION).
    
    Uses standard GATConv WITHOUT edge features.
    This tests whether learned attention can complement explicit geometry.
    
    Configuration:
    - Heads: 4
    - Out per head: 32
    - Total output: 128 (matches hidden_channels)
    - NO edge-conditioned attention
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = V8_GAT_HEADS,
        dropout: float = 0.2,
        concat: bool = True
    ):
        super().__init__()
        
        self.heads = heads
        self.concat = concat
        
        # Calculate per-head output dimension
        if concat:
            out_per_head = out_channels // heads
            assert out_per_head * heads == out_channels, \
                f"out_channels ({out_channels}) must be divisible by heads ({heads})"
        else:
            out_per_head = out_channels
        
        # Standard GATConv - NO edge features
        self.conv = GATConv(
            in_channels=in_channels,
            out_channels=out_per_head,
            heads=heads,
            concat=concat,
            dropout=dropout,
            add_self_loops=True,
            bias=True
        )
        
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        self.residual = (
            nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else nn.Identity()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor = None  # IGNORED - standard GAT
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Note: edge_attr is accepted but IGNORED.
        This is intentional - GAT uses learned attention, not edge features.
        """
        identity = self.residual(x)
        
        # GATConv - does NOT use edge_attr
        out = self.conv(x, edge_index)
        out = self.norm(out)
        out = F.relu(out + identity)
        out = self.dropout(out)
        
        return out
    
    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get attention weights for analysis.
        
        Returns:
            Tuple of (edge_index, attention_weights)
        """
        return self.conv(x, edge_index, return_attention_weights=True)


class PredictionHead(nn.Module):
    """
    Prediction head (IDENTICAL to v7).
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


class ProteinGNNv8(nn.Module):
    """
    Protein GNN with Hybrid GINE-GAT Architecture (v8).
    
    CONTROLLED ABLATION: Test attention on top of geometric features.
    
    Architecture (3 layers total):
        1. Learnable AA Embedding: index → embed_dim → hidden_dim
        2. GINEConv block 1 (geometry-driven aggregation)
        3. GATConv block   (attention-based reweighting)  ← ONLY CHANGE
        4. GINEConv block 3 (geometry-driven aggregation)
        5. Global mean pooling
        6. Separate heads for MF/BP/CC
    
    KEY DIFFERENCE FROM v7:
    - Middle layer uses GATConv instead of GINEConv
    - GAT does NOT use edge features (tests learned attention)
    - Layers 1 & 3 still use GINEConv with geometric edge features
    """
    
    def __init__(
        self,
        num_amino_acids: int = 20,
        embed_dim: int = 64,
        hidden_channels: int = 128,
        edge_dim: int = 32,           # Output dimension of edge encoder
        raw_edge_dim: int = 6,        # v7/v8: input edge features
        num_layers: int = 3,          # MUST BE 3 for v8
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,
        embedding_dropout: float = 0.1,
        gat_heads: int = V8_GAT_HEADS,
        use_edge_features: bool = True,
        use_projection: bool = True
    ):
        super().__init__()
        
        assert num_layers == 3, "v8 requires exactly 3 layers for controlled ablation"
        
        self.num_amino_acids = num_amino_acids
        self.embed_dim = embed_dim
        self.hidden_channels = hidden_channels
        self.raw_edge_dim = raw_edge_dim
        self.use_edge_features = use_edge_features
        self.gat_heads = gat_heads
        
        # =================================================================
        # LEARNABLE RESIDUE EMBEDDINGS (from v7)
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
        # GEOMETRIC EDGE ENCODER (from v7)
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
        # v8 HYBRID ARCHITECTURE: GINE → GAT → GINE
        # =================================================================
        # Layer 1: GINEConv (geometry-driven)
        self.conv1 = GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
        
        # Layer 2: GATConv (attention-based) ← THE ONLY CHANGE
        self.conv2 = GATBlock(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            heads=gat_heads,
            dropout=dropout,
            concat=True
        )
        
        # Layer 3: GINEConv (geometry-driven)
        self.conv3 = GINEBlock(hidden_channels, hidden_channels, edge_dim, dropout)
        # =================================================================
        
        # Prediction heads (UNCHANGED from v7)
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
            'gat_heads': gat_heads,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout,
            'embedding_dropout': embedding_dropout,
            'use_projection': use_projection,
            'model_version': 'v8',
            'architecture': 'GINE-GAT-GINE'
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
        
        Returns:
            Tuple of (mf_logits, bp_logits, cc_logits)
        """
        # =================================================================
        # GEOMETRIC EDGE ENCODING (same as v7)
        # =================================================================
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)
        else:
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        
        # Learnable embedding lookup
        x = self.residue_embedding(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        # =================================================================
        # v8 HYBRID MESSAGE PASSING: GINE → GAT → GINE
        # =================================================================
        # Layer 1: GINEConv with geometric edge features
        x = self.conv1(x, edge_index, edge_feat)
        
        # Layer 2: GATConv with learned attention (ignores edge_feat)
        x = self.conv2(x, edge_index, edge_feat)  # edge_feat ignored internally
        
        # Layer 3: GINEConv with geometric edge features
        x = self.conv3(x, edge_index, edge_feat)
        # =================================================================
        
        # Global pooling
        x_graph = global_mean_pool(x, batch)
        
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
        
        x = self.residue_embedding(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        x = self.conv1(x, edge_index, edge_feat)
        x = self.conv2(x, edge_index, edge_feat)
        x = self.conv3(x, edge_index, edge_feat)
        
        return global_mean_pool(x, batch)
    
    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get attention weights from the GAT middle layer.
        Useful for interpretability analysis.
        """
        if self.use_edge_features and edge_attr is not None:
            edge_feat = self.edge_encoder(edge_attr)
        else:
            num_edges = edge_index.shape[1]
            edge_feat = self.default_edge_attr.expand(num_edges, -1)
        
        x = self.residue_embedding(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        # Pass through layer 1
        x = self.conv1(x, edge_index, edge_feat)
        
        # Get attention from layer 2
        return self.conv2.get_attention_weights(x, edge_index)
    
    def get_learned_embeddings(self) -> torch.Tensor:
        """Return the learned amino acid embedding matrix."""
        return self.residue_embedding.get_embedding_matrix()
    
    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """Compute L2 regularization loss on embeddings."""
        return self.residue_embedding.get_embedding_l2_norm()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_embedding_parameters(model: ProteinGNNv8) -> int:
    """Count parameters in the embedding layer only."""
    return sum(p.numel() for p in model.residue_embedding.parameters() if p.requires_grad)


def count_edge_encoder_parameters(model: ProteinGNNv8) -> int:
    """Count parameters in the edge encoder."""
    if hasattr(model, 'edge_encoder'):
        return sum(p.numel() for p in model.edge_encoder.parameters() if p.requires_grad)
    return 0


def count_gat_parameters(model: ProteinGNNv8) -> int:
    """Count parameters in the GAT layer (v8-specific)."""
    return sum(p.numel() for p in model.conv2.parameters() if p.requires_grad)


def count_gine_parameters(model: ProteinGNNv8) -> int:
    """Count parameters in the GINEConv layers."""
    gine_params = sum(p.numel() for p in model.conv1.parameters() if p.requires_grad)
    gine_params += sum(p.numel() for p in model.conv3.parameters() if p.requires_grad)
    return gine_params


def create_v8_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    embed_dim: int = 64,
    hidden_channels: int = 128,
    edge_dim: int = 32,
    raw_edge_dim: int = 6,
    dropout: float = 0.2,
    embedding_dropout: float = 0.1,
    gat_heads: int = V8_GAT_HEADS
) -> ProteinGNNv8:
    """
    Factory function to create v8 model.
    
    v8 uses a hybrid GINE-GAT-GINE architecture:
    - Layer 1: GINEConv (geometry-driven)
    - Layer 2: GATConv (attention-based)
    - Layer 3: GINEConv (geometry-driven)
    
    Args:
        num_mf: Number of MF GO terms
        num_bp: Number of BP GO terms
        num_cc: Number of CC GO terms
        embed_dim: Amino acid embedding dimension
        hidden_channels: GNN hidden dimension (must be divisible by gat_heads)
        edge_dim: Encoded edge feature dimension
        raw_edge_dim: Raw edge feature dimension (6 for geometric)
        dropout: Dropout rate
        embedding_dropout: Dropout for embeddings
        gat_heads: Number of GAT attention heads (default: 4)
        
    Returns:
        ProteinGNNv8 model instance
    """
    # Validate GAT configuration
    assert hidden_channels % gat_heads == 0, \
        f"hidden_channels ({hidden_channels}) must be divisible by gat_heads ({gat_heads})"
    
    model = ProteinGNNv8(
        num_amino_acids=NUM_AMINO_ACIDS,
        embed_dim=embed_dim,
        hidden_channels=hidden_channels,
        edge_dim=edge_dim,
        raw_edge_dim=raw_edge_dim,
        num_layers=3,  # Fixed for v8
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        embedding_dropout=embedding_dropout,
        gat_heads=gat_heads,
        use_edge_features=True,
        use_projection=True
    )
    
    # Print v8 architecture info
    print("\n" + "=" * 60)
    print("v8 MODEL CREATED - Hybrid GINE-GAT Architecture")
    print("=" * 60)
    print(f"Total parameters: {count_parameters(model):,}")
    print(f"Embedding parameters: {count_embedding_parameters(model):,}")
    print(f"Edge encoder parameters: {count_edge_encoder_parameters(model):,}")
    print(f"GINEConv parameters (L1+L3): {count_gine_parameters(model):,}")
    print(f"GATConv parameters (L2): {count_gat_parameters(model):,}")
    print()
    print("Architecture: GINE → GAT → GINE")
    print(f"  Layer 1: GINEConv (geometry-driven)")
    print(f"  Layer 2: GATConv (attention, {gat_heads} heads)")
    print(f"  Layer 3: GINEConv (geometry-driven)")
    print()
    print(f"Node features: Learnable embeddings ({embed_dim}-dim → {hidden_channels}-dim)")
    print(f"Edge features: 6-dim raw → {edge_dim}-dim encoded")
    print(f"  [0]: Distance (RBF expanded)")
    print(f"  [1-3]: Direction vector (x, y, z)")
    print(f"  [4]: Mean angle with neighbors")
    print(f"  [5]: Angle standard deviation")
    print("=" * 60)
    
    return model


def analyze_learned_embeddings(model: ProteinGNNv8) -> dict:
    """Analyze the learned amino acid embeddings."""
    embeddings = model.get_learned_embeddings()
    
    # Compute statistics
    norms = torch.norm(embeddings, dim=1)
    
    analysis = {
        'embedding_shape': list(embeddings.shape),
        'l2_norm': norms.mean().item(),
        'mean_norm': norms.mean().item(),
        'std_norm': norms.std().item(),
        'min_norm': norms.min().item(),
        'max_norm': norms.max().item(),
        'per_aa_norms': {aa: norms[i].item() for i, aa in enumerate(AMINO_ACIDS)}
    }
    
    return analysis


# For backward compatibility
V8_RAW_EDGE_DIM = V8_RAW_EDGE_DIM
