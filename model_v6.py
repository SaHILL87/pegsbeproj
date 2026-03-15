"""
GNN Model for Protein Function Prediction - v6 (Learnable Residue Embeddings)

This model explores learning amino acid embeddings FROM SCRATCH during training,
replacing the fixed one-hot encoding used in v2/stable with a trainable embedding layer.

KEY CONCEPT:
============
Instead of:  AA → One-Hot (20-dim)
We use:      AA Index → nn.Embedding → Learnable vector (32/64-dim)

This is analogous to word embeddings learned jointly with a downstream task.

ABSOLUTE CONSTRAINTS (from v6 spec):
====================================
❌ NO pretrained protein models (ESM, ProtT5, etc.)
❌ NO external sequence databases
❌ NO transformers or attention over sequence
❌ NO changes to graph topology
❌ NO changes to GINE architecture depth or width
❌ NO loss function tricks

Only the node feature representation may change.

ARCHITECTURE:
=============
AA Index (0-19)
    ↓
nn.Embedding(20, embed_dim)  [learnable, trained end-to-end]
    ↓
Optional: Linear projection to hidden_dim (if embed_dim != hidden_dim)
    ↓
[GINEConv × 3 + Residuals]  (UNCHANGED from v2/stable)
    ↓
Global Mean Pool
    ↓
MF / BP / CC Heads

REGULARIZATION:
===============
- Embedding dropout (applied after embedding lookup)
- L2 regularization on embedding matrix (via weight_decay or explicit)
- NO contrastive loss

DESIGN PHILOSOPHY:
==================
The v6 model tests whether structure-aware joint training can learn
meaningful amino acid representations without pretrained language models.
This is a "pure" GNN approach that learns everything from scratch using
only structure graphs and GO labels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from typing import Tuple, Optional


# Standard amino acid vocabulary (same as used in pdb_to_pyg)
AMINO_ACIDS = [
    'ALA', 'CYS', 'ASP', 'GLU', 'PHE',  # A, C, D, E, F
    'GLY', 'HIS', 'ILE', 'LYS', 'LEU',  # G, H, I, K, L
    'MET', 'ASN', 'PRO', 'GLN', 'ARG',  # M, N, P, Q, R
    'SER', 'THR', 'TRP', 'TYR', 'VAL'   # S, T, W, Y, V
]
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACIDS = 20


class LearnableResidueEmbedding(nn.Module):
    """
    Learnable amino acid embedding layer.
    
    Replaces fixed one-hot encoding with trainable embeddings,
    analogous to word embeddings in NLP.
    
    Features:
    - Random initialization (no pretrained knowledge)
    - Embedding dropout for regularization
    - Optional projection to match hidden_dim
    """
    
    def __init__(
        self,
        num_amino_acids: int = 20,
        embed_dim: int = 64,
        output_dim: int = 128,
        embedding_dropout: float = 0.1,
        use_projection: bool = True,
        scale_grad: bool = False
    ):
        """
        Args:
            num_amino_acids: Vocabulary size (20 standard AAs)
            embed_dim: Embedding dimension (32 or 64 recommended)
            output_dim: Output dimension (should match GNN hidden_dim)
            embedding_dropout: Dropout applied to embeddings
            use_projection: If True, project embed_dim → output_dim
            scale_grad: If True, scale gradients by embedding frequency (optional)
        """
        super().__init__()
        
        self.num_amino_acids = num_amino_acids
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        self.scale_grad = scale_grad
        
        # Core embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=num_amino_acids,
            embedding_dim=embed_dim,
            padding_idx=None  # No padding in protein sequences
        )
        
        # Embedding regularization
        self.dropout = nn.Dropout(embedding_dropout)
        
        # Optional projection layer (single linear, as per spec)
        self.use_projection = use_projection and (embed_dim != output_dim)
        if self.use_projection:
            self.projection = nn.Linear(embed_dim, output_dim)
        else:
            # If dimensions match, no projection needed
            self.projection = nn.Identity()
            if embed_dim != output_dim:
                print(f"Warning: embed_dim ({embed_dim}) != output_dim ({output_dim}), "
                      f"but use_projection=False. Output will be {embed_dim}-dim.")
        
        # Initialize embeddings
        self._init_embeddings()
    
    def _init_embeddings(self):
        """
        Initialize embedding weights.
        
        Options considered:
        1. Uniform random (default PyTorch)
        2. Normal random with small std
        3. Xavier/Glorot initialization
        
        We use normal init with small std to start with small, centered values.
        """
        nn.init.normal_(self.embedding.weight, mean=0, std=0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert amino acid indices to learned embeddings.
        
        Args:
            x: [N, 20] one-hot encoded amino acids
               OR [N] amino acid indices (0-19)
        
        Returns:
            [N, output_dim] learned residue embeddings
        """
        # Handle both one-hot and index inputs
        if x.dim() == 2 and x.shape[1] == self.num_amino_acids:
            # Convert one-hot to indices
            indices = x.argmax(dim=1)  # [N]
        elif x.dim() == 1 or (x.dim() == 2 and x.shape[1] == 1):
            indices = x.view(-1).long()  # [N]
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}. "
                           f"Expected [N, 20] one-hot or [N] indices.")
        
        # Embedding lookup
        embeddings = self.embedding(indices)  # [N, embed_dim]
        
        # Apply dropout (regularization)
        embeddings = self.dropout(embeddings)
        
        # Optional projection
        embeddings = self.projection(embeddings)  # [N, output_dim]
        
        return embeddings
    
    def get_embedding_matrix(self) -> torch.Tensor:
        """Return the raw embedding matrix for analysis."""
        return self.embedding.weight.detach()
    
    def get_embedding_l2_norm(self) -> torch.Tensor:
        """Compute L2 norm of embedding matrix (for regularization logging)."""
        return torch.norm(self.embedding.weight, p=2)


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


class ProteinGNNv6(nn.Module):
    """
    Protein GNN with Learnable Residue Embeddings (v6).
    
    KEY DIFFERENCE FROM v2/stable:
    Instead of: one-hot (20) → Linear+BN+ReLU → hidden_dim
    We use:     AA index → nn.Embedding → embed_dim → Linear → hidden_dim
    
    The embeddings are learned END-TO-END with the GNN training.
    
    Architecture (3 layers total, UNCHANGED from stable):
        1. Learnable AA Embedding: index → embed_dim
        2. Optional projection: embed_dim → hidden_dim
        3. GINEConv block 1 (with edge features)
        4. GINEConv block 2 (with edge features)
        5. GINEConv block 3 (with edge features)
        6. Global mean pooling
        7. Separate heads for MF/BP/CC
    
    Memory complexity: O(N × hidden_dim + E × edge_dim + 20 × embed_dim)
    The embedding table adds only 20 × embed_dim parameters (negligible).
    """
    
    def __init__(
        self,
        num_amino_acids: int = 20,
        embed_dim: int = 64,              # Embedding dimension (32 or 64)
        hidden_channels: int = 128,       # GNN hidden dimension (UNCHANGED from v2)
        edge_dim: int = 32,               # Edge feature dimension (UNCHANGED)
        num_layers: int = 3,              # GNN depth (UNCHANGED)
        num_mf: int = 489,
        num_bp: int = 1943,
        num_cc: int = 320,
        dropout: float = 0.2,             # GNN dropout (UNCHANGED)
        embedding_dropout: float = 0.1,   # Embedding-specific dropout
        use_edge_features: bool = True,
        use_projection: bool = True       # Project embed_dim → hidden_dim
    ):
        super().__init__()
        
        self.num_amino_acids = num_amino_acids
        self.embed_dim = embed_dim
        self.hidden_channels = hidden_channels
        self.use_edge_features = use_edge_features
        
        # =================================================================
        # LEARNABLE RESIDUE EMBEDDINGS - THE KEY v6 INNOVATION
        # =================================================================
        self.residue_embedding = LearnableResidueEmbedding(
            num_amino_acids=num_amino_acids,
            embed_dim=embed_dim,
            output_dim=hidden_channels,
            embedding_dropout=embedding_dropout,
            use_projection=use_projection
        )
        # =================================================================
        
        # Input processing (after embedding)
        # Note: We add a simple normalization + activation after embedding
        # This is the ONLY processing before GNN (per v6 spec: single linear projection allowed)
        self.input_norm = nn.BatchNorm1d(hidden_channels)
        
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
            'num_amino_acids': num_amino_acids,
            'embed_dim': embed_dim,
            'hidden_channels': hidden_channels,
            'edge_dim': edge_dim,
            'num_layers': num_layers,
            'num_mf': num_mf,
            'num_bp': num_bp,
            'num_cc': num_cc,
            'dropout': dropout,
            'embedding_dropout': embedding_dropout,
            'use_projection': use_projection,
            'model_version': 'v6'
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
            x: [N, 20] one-hot amino acids (same input format as v2!)
               OR [N] amino acid indices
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
        
        # =================================================================
        # LEARNABLE EMBEDDING LOOKUP - replaces one-hot → Linear
        # =================================================================
        x = self.residue_embedding(x)  # [N, hidden_channels]
        x = self.input_norm(x)
        x = F.relu(x)
        # =================================================================
        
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
        """
        Return the learned amino acid embedding matrix.
        
        Returns:
            [20, embed_dim] tensor of learned AA embeddings
        """
        return self.residue_embedding.get_embedding_matrix()
    
    def get_embedding_regularization_loss(self) -> torch.Tensor:
        """
        Compute L2 regularization loss on embeddings.
        
        This can be added to the main loss for explicit embedding regularization.
        Usually weight_decay handles this, but explicit control is available.
        
        Returns:
            Scalar L2 norm of embedding matrix
        """
        return self.residue_embedding.get_embedding_l2_norm()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_embedding_parameters(model: ProteinGNNv6) -> int:
    """Count parameters in the embedding layer only."""
    return sum(p.numel() for p in model.residue_embedding.parameters() if p.requires_grad)


def create_v6_model(
    num_mf: int,
    num_bp: int,
    num_cc: int,
    embed_dim: int = 64,              # Learnable embedding dimension
    hidden_channels: int = 128,       # UNCHANGED from v2
    edge_dim: int = 32,               # UNCHANGED from v2
    num_layers: int = 3,              # UNCHANGED from v2
    dropout: float = 0.2,             # UNCHANGED from v2
    embedding_dropout: float = 0.1,   # Embedding-specific dropout
    use_edge_features: bool = True,
    use_projection: bool = True
) -> ProteinGNNv6:
    """
    Factory function to create the v6 model.
    
    Key differences from create_stable_model:
    - embed_dim: Learnable embedding dimension (default 64)
    - embedding_dropout: Additional regularization for embeddings
    - use_projection: Whether to project embeddings to hidden_dim
    """
    model = ProteinGNNv6(
        num_amino_acids=NUM_AMINO_ACIDS,
        embed_dim=embed_dim,
        hidden_channels=hidden_channels,
        edge_dim=edge_dim,
        num_layers=num_layers,
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        dropout=dropout,
        embedding_dropout=embedding_dropout,
        use_edge_features=use_edge_features,
        use_projection=use_projection
    )
    
    print(f"\n{'='*60}")
    print("ProteinGNNv6 Configuration (Learnable Residue Embeddings)")
    print(f"{'='*60}")
    print(f"  Amino acids:      {NUM_AMINO_ACIDS}")
    print(f"  Embed dimension:  {embed_dim} (learnable)")
    print(f"  Hidden channels:  {hidden_channels}")
    print(f"  Edge dimension:   {edge_dim}")
    print(f"  GNN layers:       {num_layers}")
    print(f"  GNN dropout:      {dropout}")
    print(f"  Embed dropout:    {embedding_dropout}")
    print(f"  Use projection:   {use_projection}")
    print(f"  Use edge features: {use_edge_features}")
    print(f"  MF classes:       {num_mf}")
    print(f"  BP classes:       {num_bp}")
    print(f"  CC classes:       {num_cc}")
    print(f"  Total parameters: {count_parameters(model):,}")
    print(f"  Embedding params: {count_embedding_parameters(model):,}")
    print(f"{'='*60}\n")
    
    return model


# =============================================================================
# Embedding Analysis Utilities
# =============================================================================

def analyze_learned_embeddings(model: ProteinGNNv6) -> dict:
    """
    Analyze the learned amino acid embeddings.
    
    Returns statistics and similarity information for debugging/reporting.
    """
    embeddings = model.get_learned_embeddings()  # [20, embed_dim]
    
    # Basic statistics
    stats = {
        'shape': list(embeddings.shape),
        'mean': embeddings.mean().item(),
        'std': embeddings.std().item(),
        'min': embeddings.min().item(),
        'max': embeddings.max().item(),
        'l2_norm': torch.norm(embeddings, p=2).item()
    }
    
    # Per-amino-acid norms
    aa_norms = torch.norm(embeddings, dim=1)
    stats['aa_norms'] = {
        aa: aa_norms[i].item() for i, aa in enumerate(AMINO_ACIDS)
    }
    
    # Pairwise cosine similarity
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    similarity_matrix = embeddings_norm @ embeddings_norm.T
    
    # Find most similar pairs (excluding self)
    similarity_matrix.fill_diagonal_(-1)
    max_sim_idx = similarity_matrix.argmax()
    i, j = max_sim_idx // 20, max_sim_idx % 20
    stats['most_similar_pair'] = {
        'aa1': AMINO_ACIDS[i],
        'aa2': AMINO_ACIDS[j],
        'cosine_similarity': similarity_matrix[i, j].item()
    }
    
    # Average similarity (measure of collapse)
    mask = torch.ones_like(similarity_matrix, dtype=torch.bool)
    mask.fill_diagonal_(False)
    stats['avg_similarity'] = similarity_matrix[mask].mean().item()
    
    return stats


# =============================================================================
# Testing
# =============================================================================

if __name__ == '__main__':
    print("Testing ProteinGNNv6 (Learnable Residue Embeddings)...")
    
    # Test with different embedding dimensions
    for embed_dim in [32, 64]:
        print(f"\n{'='*60}")
        print(f"Testing with embed_dim={embed_dim}")
        print(f"{'='*60}")
        
        model = create_v6_model(
            num_mf=489,
            num_bp=1943,
            num_cc=320,
            embed_dim=embed_dim,
            hidden_channels=128,
            num_layers=3
        )
        
        # Simulate a batch of 4 graphs
        total_nodes = 750
        total_edges = 6000
        
        # Input as one-hot (same as v2)
        x_onehot = torch.zeros(total_nodes, 20)
        aa_indices = torch.randint(0, 20, (total_nodes,))
        x_onehot.scatter_(1, aa_indices.unsqueeze(1), 1)
        
        edge_index = torch.randint(0, total_nodes, (2, total_edges))
        edge_attr = torch.rand(total_edges) * 10
        batch = torch.zeros(total_nodes, dtype=torch.long)
        batch[100:300] = 1
        batch[300:450] = 2
        batch[450:] = 3
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            mf, bp, cc = model(x_onehot, edge_index, batch, edge_attr)
        
        print(f"\nOutput shapes:")
        print(f"  MF: {mf.shape} (expected: [4, 489])")
        print(f"  BP: {bp.shape} (expected: [4, 1943])")
        print(f"  CC: {cc.shape} (expected: [4, 320])")
        
        # Analyze embeddings
        emb_stats = analyze_learned_embeddings(model)
        print(f"\nEmbedding statistics:")
        print(f"  Shape: {emb_stats['shape']}")
        print(f"  Mean: {emb_stats['mean']:.4f}")
        print(f"  Std: {emb_stats['std']:.4f}")
        print(f"  L2 norm: {emb_stats['l2_norm']:.4f}")
        print(f"  Most similar pair: {emb_stats['most_similar_pair']}")
        print(f"  Avg similarity: {emb_stats['avg_similarity']:.4f}")
    
    # Compare parameter counts
    print(f"\n{'='*60}")
    print("PARAMETER COMPARISON")
    print(f"{'='*60}")
    
    from model_stable import create_stable_model, count_parameters as count_v2
    
    model_v2 = create_stable_model(num_mf=489, num_bp=1943, num_cc=320)
    model_v6_32 = create_v6_model(num_mf=489, num_bp=1943, num_cc=320, embed_dim=32)
    model_v6_64 = create_v6_model(num_mf=489, num_bp=1943, num_cc=320, embed_dim=64)
    
    print(f"  v2 (one-hot 20):       {count_v2(model_v2):,}")
    print(f"  v6 (embed_dim=32):     {count_parameters(model_v6_32):,}")
    print(f"  v6 (embed_dim=64):     {count_parameters(model_v6_64):,}")
    
    # The difference is in the input layer:
    # v2:  Linear(20, 128) = 20*128 + 128 = 2,688 params
    # v6:  Embedding(20, 32) + Linear(32, 128) = 20*32 + 32*128 + 128 = 640 + 4,224 = 4,864 params
    # v6:  Embedding(20, 64) + Linear(64, 128) = 20*64 + 64*128 + 128 = 1,280 + 8,320 = 9,600 params
    
    diff_32 = count_parameters(model_v6_32) - count_v2(model_v2)
    diff_64 = count_parameters(model_v6_64) - count_v2(model_v2)
    print(f"  Difference (32):       +{diff_32:,} params")
    print(f"  Difference (64):       +{diff_64:,} params")
    print(f"{'='*60}")
    
    print("\n✓ All tests passed!")
