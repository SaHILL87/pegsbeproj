# %% [markdown]
# # ProteinGNN Training for GO Term Prediction
# 
# This notebook trains a Graph Neural Network (GNN) to predict Gene Ontology (GO) terms 
# from protein structure graphs. The model uses GraphSAGE and GAT layers to learn 
# structural patterns and predict functions across three ontologies:
# - **MF**: Molecular Function
# - **BP**: Biological Process  
# - **CC**: Cellular Component
#
# ## GPU Recommendation
# For the **free tier**, use **Kaggle's Tesla P100 GPU** which provides:
# - 16GB GPU memory (sufficient for batch_size=32-64)
# - Good balance of training speed and availability
# 
# To enable GPU: Settings → Accelerator → GPU P100

# %% [markdown]
# ## 1. Setup and Installation

# %%
# Import all required libraries
import os
import time
import json
import random
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm.notebook import tqdm

from sklearn.metrics import precision_recall_curve, auc

# PyTorch Geometric imports
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool, global_max_pool, BatchNorm

# %%
# Verify GPU availability
print("=" * 60)
print("Environment Setup")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("WARNING: No GPU detected! Training will be slow.")
print("=" * 60)

# %% [markdown]
# ## 2. Dataset Configuration
# 
# Configure paths to your Kaggle dataset

# %%
# ============================================================================
# CONFIGURATION - Update these paths based on your Kaggle dataset structure
# ============================================================================

# Path to your uploaded Kaggle dataset
# After adding the dataset, it will be available at /kaggle/input/<dataset-name>/
DATASET_PATH = "/kaggle/input/pdb-graph"

# Path to the graphs directory (contains graphs_batch_*.pt files)
GRAPHS_DIR = os.path.join(DATASET_PATH, "graphs/graphs")

# Path to the annotation file
ANNOTATION_FILE = os.path.join(DATASET_PATH, "nrPDB-GO_2019.06.18_annot.tsv")

# Output directory for checkpoints (Kaggle allows writing to /kaggle/working/)
OUTPUT_DIR = "/kaggle/working/checkpoints"

# Training hyperparameters
BATCH_SIZE = 4         # Further reduced due to GPU memory constraints
GRADIENT_ACCUMULATION_STEPS = 2  # Effective batch size = 4 * 2 = 8
HIDDEN_DIM = 128       # Reduced from 256 to save memory
GAT_HEADS = 2          # Reduced from 4 to save memory
DROPOUT = 0.3          # Dropout probability
LEARNING_RATE = 1e-3   # Initial learning rate
WEIGHT_DECAY = 1e-4    # L2 regularization
EPOCHS = 50            # Maximum epochs (early stopping will kick in earlier)
EARLY_STOPPING_PATIENCE = 15
SCHEDULER_PATIENCE = 5
SEED = 42

# %%
# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

# Check if dataset paths exist
print(f"\nChecking dataset paths...")
print(f"Graphs directory exists: {os.path.exists(GRAPHS_DIR)}")
print(f"Annotation file exists: {os.path.exists(ANNOTATION_FILE)}")

if os.path.exists(GRAPHS_DIR):
    batch_files = [f for f in os.listdir(GRAPHS_DIR) if f.startswith('graphs_batch_') and f.endswith('.pt')]
    print(f"Found {len(batch_files)} graph batch files")

# %% [markdown]
# ## 3. Model Architecture
# 
# ProteinGNN: GraphSAGE + GAT for protein function prediction

# %%
class PredictionHead(nn.Module):
    """MLP prediction head for multi-label classification."""
    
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
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ProteinGNN(nn.Module):
    """
    Graph Neural Network for protein function prediction.
    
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
        input_dim: int = 20,
        hidden_dim: int = 256,
        num_mf_classes: int = 489,
        num_bp_classes: int = 1943,
        num_cc_classes: int = 320,
        num_gat_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # GraphSAGE layers
        self.sage1 = SAGEConv(input_dim, hidden_dim)
        self.bn1 = BatchNorm(hidden_dim)
        
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)
        
        # GAT layer
        self.gat = GATConv(
            hidden_dim, hidden_dim, 
            heads=num_gat_heads, 
            concat=False,
            dropout=dropout
        )
        self.bn_gat = BatchNorm(hidden_dim)
        
        # Global pooling output dimension
        pool_dim = hidden_dim * 2
        
        # Prediction heads
        self.mf_head = PredictionHead(pool_dim, hidden_dim, num_mf_classes, dropout)
        self.bp_head = PredictionHead(pool_dim, hidden_dim, num_bp_classes, dropout)
        self.cc_head = PredictionHead(pool_dim, hidden_dim, num_cc_classes, dropout)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, batch, edge_attr=None):
        # GraphSAGE layers
        h = self.sage1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        h = self.sage2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        # GAT layer
        h = self.gat(h, edge_index)
        h = self.bn_gat(h)
        h = F.relu(h)
        
        # Global pooling
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        embedding = torch.cat([h_mean, h_max], dim=1)
        
        # Prediction heads
        mf_logits = self.mf_head(embedding)
        bp_logits = self.bp_head(embedding)
        cc_logits = self.cc_head(embedding)
        
        return mf_logits, bp_logits, cc_logits, embedding


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# %% [markdown]
# ## 4. Memory-Efficient Dataset Class (Lazy Loading)
# 
# This version loads graphs on-demand instead of all into RAM

# %%
class GraphIndex:
    """
    Index mapping PDB IDs to their batch file and position.
    Loads graphs lazily from disk to save RAM.
    """
    
    def __init__(self, graphs_dir: str, annotations: dict):
        self.graphs_dir = graphs_dir
        self.annotations = annotations
        self.index = {}  # pdb_id -> (batch_file, position_in_batch)
        self.pdb_ids = []
        
        self._build_index()
    
    def _build_index(self):
        """Create index without loading graphs into memory."""
        batch_files = sorted([
            f for f in os.listdir(self.graphs_dir) 
            if f.startswith('graphs_batch_') and f.endswith('.pt')
        ])
        
        print(f"Building graph index from {len(batch_files)} batch files...")
        
        for batch_file in tqdm(batch_files, desc="Indexing graphs"):
            batch_path = os.path.join(self.graphs_dir, batch_file)
            try:
                # Load batch just to get PDB IDs, then free memory
                batch_graphs = torch.load(batch_path, weights_only=False, map_location='cpu')
                for pos, graph in enumerate(batch_graphs):
                    if hasattr(graph, 'pdb_id'):
                        pdb_id = graph.pdb_id
                        if pdb_id in self.annotations:
                            self.index[pdb_id] = (batch_file, pos)
                            self.pdb_ids.append(pdb_id)
                # Free memory immediately
                del batch_graphs
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                import gc
                gc.collect()
            except Exception as e:
                print(f"Error indexing {batch_file}: {e}")
        
        print(f"Indexed {len(self.pdb_ids)} graphs with annotations")
    
    def get_graph(self, pdb_id: str):
        """Load a single graph from disk."""
        if pdb_id not in self.index:
            return None
        
        batch_file, pos = self.index[pdb_id]
        batch_path = os.path.join(self.graphs_dir, batch_file)
        batch_graphs = torch.load(batch_path, weights_only=False, map_location='cpu')
        graph = batch_graphs[pos]
        del batch_graphs
        return graph


# Shared cache for loaded batches (LRU-style)
class BatchCache:
    """Cache recently loaded batches to avoid repeated disk reads."""
    
    def __init__(self, graphs_dir: str, max_batches: int = 3):
        self.graphs_dir = graphs_dir
        self.max_batches = max_batches
        self.cache = {}  # batch_file -> list of graphs
        self.access_order = []  # For LRU eviction
    
    def get_graph(self, batch_file: str, pos: int):
        """Get a graph from cache or load from disk."""
        if batch_file not in self.cache:
            # Evict oldest if cache is full
            if len(self.cache) >= self.max_batches:
                oldest = self.access_order.pop(0)
                del self.cache[oldest]
                import gc
                gc.collect()
            
            # Load batch
            batch_path = os.path.join(self.graphs_dir, batch_file)
            self.cache[batch_file] = torch.load(batch_path, weights_only=False, map_location='cpu')
            self.access_order.append(batch_file)
        else:
            # Move to end (most recently used)
            if batch_file in self.access_order:
                self.access_order.remove(batch_file)
            self.access_order.append(batch_file)
        
        return self.cache[batch_file][pos]


class ProteinGODataset(Dataset):
    """Memory-efficient dataset with lazy loading."""
    
    # Class-level shared resources
    _shared_index = None
    _shared_cache = None
    _shared_annotations = None
    _shared_mf_terms = None
    _shared_bp_terms = None
    _shared_cc_terms = None
    
    def __init__(
        self,
        graphs_dir: str,
        annotation_file: str,
        split: str = 'train',
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42
    ):
        self.graphs_dir = graphs_dir
        self.annotation_file = annotation_file
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        
        # Load annotations (shared across all splits)
        if ProteinGODataset._shared_annotations is None:
            self._load_annotations()
        else:
            self.annotations = ProteinGODataset._shared_annotations
            self.mf_terms = ProteinGODataset._shared_mf_terms
            self.bp_terms = ProteinGODataset._shared_bp_terms
            self.cc_terms = ProteinGODataset._shared_cc_terms
            self.mf_to_idx = {term: i for i, term in enumerate(self.mf_terms)}
            self.bp_to_idx = {term: i for i, term in enumerate(self.bp_terms)}
            self.cc_to_idx = {term: i for i, term in enumerate(self.cc_terms)}
            self.num_mf = len(self.mf_terms)
            self.num_bp = len(self.bp_terms)
            self.num_cc = len(self.cc_terms)
        
        # Build index (shared across all splits)
        if ProteinGODataset._shared_index is None:
            ProteinGODataset._shared_index = GraphIndex(graphs_dir, self.annotations)
            ProteinGODataset._shared_cache = BatchCache(graphs_dir, max_batches=3)
        
        self.index = ProteinGODataset._shared_index
        self.cache = ProteinGODataset._shared_cache
        self.pdb_ids = self.index.pdb_ids
        
        # Create split
        self._create_split()
        
        super().__init__(None, None, None)
    
    def _load_annotations(self):
        """Parse GO annotation file."""
        with open(self.annotation_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        self.mf_terms = lines[1].strip().split('\t')
        self.bp_terms = lines[5].strip().split('\t')
        self.cc_terms = lines[9].strip().split('\t')
        
        self.mf_to_idx = {term: i for i, term in enumerate(self.mf_terms)}
        self.bp_to_idx = {term: i for i, term in enumerate(self.bp_terms)}
        self.cc_to_idx = {term: i for i, term in enumerate(self.cc_terms)}
        
        self.num_mf = len(self.mf_terms)
        self.num_bp = len(self.bp_terms)
        self.num_cc = len(self.cc_terms)
        
        print(f"GO vocabulary: MF={self.num_mf}, BP={self.num_bp}, CC={self.num_cc}")
        
        self.annotations = {}
        for line in lines[13:]:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                pdb_chain = parts[0]
                pdb_id = pdb_chain.split('-')[0]
                
                mf_labels = [t for t in parts[1].split(',') if t]
                bp_labels = [t for t in parts[2].split(',') if t]
                cc_labels = [t for t in parts[3].split(',') if t] if len(parts) > 3 else []
                
                self.annotations[pdb_id] = {
                    'mf': mf_labels,
                    'bp': bp_labels,
                    'cc': cc_labels
                }
        
        print(f"Loaded annotations for {len(self.annotations)} PDB entries")
        
        # Store in class for sharing
        ProteinGODataset._shared_annotations = self.annotations
        ProteinGODataset._shared_mf_terms = self.mf_terms
        ProteinGODataset._shared_bp_terms = self.bp_terms
        ProteinGODataset._shared_cc_terms = self.cc_terms
    
    def _create_split(self):
        """Split data into train/val/test."""
        random.seed(self.seed)
        
        shuffled_ids = self.pdb_ids.copy()
        random.shuffle(shuffled_ids)
        
        n = len(shuffled_ids)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))
        
        if self.split == 'train':
            self.split_ids = shuffled_ids[:train_end]
        elif self.split == 'val':
            self.split_ids = shuffled_ids[train_end:val_end]
        else:
            self.split_ids = shuffled_ids[val_end:]
        
        print(f"{self.split.upper()} split: {len(self.split_ids)} samples")
    
    def _create_label_vector(self, labels: List[str], term_to_idx: Dict, num_classes: int) -> torch.Tensor:
        """Convert GO terms to multi-hot vector."""
        vector = torch.zeros(num_classes, dtype=torch.float32)
        for term in labels:
            if term in term_to_idx:
                vector[term_to_idx[term]] = 1.0
        return vector
    
    def len(self) -> int:
        return len(self.split_ids)
    
    def get(self, idx: int) -> Data:
        """Get a single sample (lazy loading from disk)."""
        pdb_id = self.split_ids[idx]
        
        # Load graph from cache
        batch_file, pos = self.index.index[pdb_id]
        graph = self.cache.get_graph(batch_file, pos)
        
        annot = self.annotations[pdb_id]
        
        y_mf = self._create_label_vector(annot['mf'], self.mf_to_idx, self.num_mf)
        y_bp = self._create_label_vector(annot['bp'], self.bp_to_idx, self.num_bp)
        y_cc = self._create_label_vector(annot['cc'], self.cc_to_idx, self.num_cc)
        
        data = Data(
            x=graph.x,
            edge_index=graph.edge_index,
            edge_attr=graph.edge_attr if hasattr(graph, 'edge_attr') else None,
            y_mf=y_mf,
            y_bp=y_bp,
            y_cc=y_cc,
            pdb_id=pdb_id,
            num_nodes=graph.num_nodes
        )
        
        return data
    
    def compute_class_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute class weights for imbalanced labels."""
        mf_counts = torch.zeros(self.num_mf)
        bp_counts = torch.zeros(self.num_bp)
        cc_counts = torch.zeros(self.num_cc)
        
        for pdb_id in self.split_ids:
            annot = self.annotations[pdb_id]
            for term in annot['mf']:
                if term in self.mf_to_idx:
                    mf_counts[self.mf_to_idx[term]] += 1
            for term in annot['bp']:
                if term in self.bp_to_idx:
                    bp_counts[self.bp_to_idx[term]] += 1
            for term in annot['cc']:
                if term in self.cc_to_idx:
                    cc_counts[self.cc_to_idx[term]] += 1
        
        n = len(self.split_ids)
        
        def compute_weights(counts, n):
            weights = torch.zeros_like(counts)
            for i, count in enumerate(counts):
                if count > 0:
                    weights[i] = (n - count) / count
                else:
                    weights[i] = 1.0
            return weights
        
        return compute_weights(mf_counts, n), compute_weights(bp_counts, n), compute_weights(cc_counts, n)


# %%
# Reset shared state (run this cell if you need to reload data)
def reset_dataset_cache():
    """Reset shared dataset resources - use if you need to reload data."""
    ProteinGODataset._shared_index = None
    ProteinGODataset._shared_cache = None
    ProteinGODataset._shared_annotations = None
    ProteinGODataset._shared_mf_terms = None
    ProteinGODataset._shared_bp_terms = None
    ProteinGODataset._shared_cc_terms = None
    import gc
    gc.collect()
    print("Dataset cache reset.")

# %% [markdown]
# ## 5. Metrics

# %%
def compute_micro_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute micro-averaged AUPRC."""
    y_true_flat = y_true.ravel()
    y_score_flat = y_score.ravel()
    
    if y_true_flat.sum() == 0:
        return 0.0
    
    precision, recall, _ = precision_recall_curve(y_true_flat, y_score_flat)
    return auc(recall, precision)


def compute_fmax(y_true: np.ndarray, y_score: np.ndarray, num_thresholds: int = 100) -> Tuple[float, float]:
    """Compute Fmax (maximum F1 score across thresholds)."""
    thresholds = np.linspace(0.01, 0.99, num_thresholds)
    
    best_f1 = 0.0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        
        precisions = []
        recalls = []
        
        for i in range(len(y_true)):
            tp = np.sum((y_pred[i] == 1) & (y_true[i] == 1))
            fp = np.sum((y_pred[i] == 1) & (y_true[i] == 0))
            fn = np.sum((y_pred[i] == 0) & (y_true[i] == 1))
            
            if tp + fp > 0:
                precisions.append(tp / (tp + fp))
            if tp + fn > 0:
                recalls.append(tp / (tp + fn))
        
        if len(precisions) > 0 and len(recalls) > 0:
            avg_precision = np.mean(precisions)
            avg_recall = np.mean(recalls)
            
            if avg_precision + avg_recall > 0:
                f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
    
    return best_f1, best_threshold


class MetricsTracker:
    """Track metrics during training/evaluation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.mf_preds = []
        self.mf_labels = []
        self.bp_preds = []
        self.bp_labels = []
        self.cc_preds = []
        self.cc_labels = []
    
    def update(self, mf_logits, bp_logits, cc_logits, mf_labels, bp_labels, cc_labels):
        mf_probs = torch.sigmoid(mf_logits).detach().cpu().numpy()
        bp_probs = torch.sigmoid(bp_logits).detach().cpu().numpy()
        cc_probs = torch.sigmoid(cc_logits).detach().cpu().numpy()
        
        self.mf_preds.append(mf_probs)
        self.mf_labels.append(mf_labels.detach().cpu().numpy())
        self.bp_preds.append(bp_probs)
        self.bp_labels.append(bp_labels.detach().cpu().numpy())
        self.cc_preds.append(cc_probs)
        self.cc_labels.append(cc_labels.detach().cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        mf_preds = np.concatenate(self.mf_preds, axis=0)
        mf_labels = np.concatenate(self.mf_labels, axis=0)
        bp_preds = np.concatenate(self.bp_preds, axis=0)
        bp_labels = np.concatenate(self.bp_labels, axis=0)
        cc_preds = np.concatenate(self.cc_preds, axis=0)
        cc_labels = np.concatenate(self.cc_labels, axis=0)
        
        metrics = {}
        
        # MF metrics
        if mf_labels.sum() > 0:
            metrics['mf_auprc'] = compute_micro_auprc(mf_labels, mf_preds)
            metrics['mf_fmax'], metrics['mf_threshold'] = compute_fmax(mf_labels, mf_preds)
        else:
            metrics['mf_auprc'] = 0.0
            metrics['mf_fmax'] = 0.0
            metrics['mf_threshold'] = 0.5
        
        # BP metrics
        if bp_labels.sum() > 0:
            metrics['bp_auprc'] = compute_micro_auprc(bp_labels, bp_preds)
            metrics['bp_fmax'], metrics['bp_threshold'] = compute_fmax(bp_labels, bp_preds)
        else:
            metrics['bp_auprc'] = 0.0
            metrics['bp_fmax'] = 0.0
            metrics['bp_threshold'] = 0.5
        
        # CC metrics
        if cc_labels.sum() > 0:
            metrics['cc_auprc'] = compute_micro_auprc(cc_labels, cc_preds)
            metrics['cc_fmax'], metrics['cc_threshold'] = compute_fmax(cc_labels, cc_preds)
        else:
            metrics['cc_auprc'] = 0.0
            metrics['cc_fmax'] = 0.0
            metrics['cc_threshold'] = 0.5
        
        metrics['avg_auprc'] = (metrics['mf_auprc'] + metrics['bp_auprc'] + metrics['cc_auprc']) / 3
        metrics['avg_fmax'] = (metrics['mf_fmax'] + metrics['bp_fmax'] + metrics['cc_fmax']) / 3
        
        return metrics

# %% [markdown]
# ## 6. Training Functions

# %%
def train_epoch(model, train_loader, optimizer, criterion_mf, criterion_bp, criterion_cc, device, metrics_tracker, gradient_accumulation_steps=1):
    """Train for one epoch."""
    model.train()
    metrics_tracker.reset()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(pbar):
        batch = batch.to(device)
        
        mf_logits, bp_logits, cc_logits, _ = model(
            batch.x, batch.edge_index, batch.batch,
            batch.edge_attr if hasattr(batch, 'edge_attr') else None
        )
        
        # Reshape labels from [batch_size * num_classes] to [batch_size, num_classes]
        batch_size = mf_logits.size(0)
        y_mf = batch.y_mf.view(batch_size, -1)
        y_bp = batch.y_bp.view(batch_size, -1)
        y_cc = batch.y_cc.view(batch_size, -1)
        
        loss_mf = criterion_mf(mf_logits, y_mf)
        loss_bp = criterion_bp(bp_logits, y_bp)
        loss_cc = criterion_cc(cc_logits, y_cc)
        
        loss = (loss_mf + loss_bp + loss_cc) / gradient_accumulation_steps
        
        loss.backward()
        
        # Update weights every N batches
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        # Track metrics (use unscaled loss for tracking)
        actual_loss = loss.item() * gradient_accumulation_steps
        metrics_tracker.update(mf_logits, bp_logits, cc_logits, y_mf, y_bp, y_cc)
        
        total_loss += actual_loss
        num_batches += 1
        
        pbar.set_postfix({'loss': f'{actual_loss:.4f}'})
        
        # Aggressive memory clearing
        del mf_logits, bp_logits, cc_logits, y_mf, y_bp, y_cc, loss_mf, loss_bp, loss_cc, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Final optimizer step if there are remaining gradients
    if (batch_idx + 1) % gradient_accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
    
    metrics = metrics_tracker.compute()
    metrics['loss'] = total_loss / num_batches
    
    return metrics


@torch.no_grad()
def evaluate(model, data_loader, criterion_mf, criterion_bp, criterion_cc, device, metrics_tracker, desc="Evaluating"):
    """Evaluate model."""
    model.eval()
    metrics_tracker.reset()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(data_loader, desc=desc, leave=False)
    
    for batch in pbar:
        batch = batch.to(device)
        
        mf_logits, bp_logits, cc_logits, _ = model(
            batch.x, batch.edge_index, batch.batch,
            batch.edge_attr if hasattr(batch, 'edge_attr') else None
        )
        
        # Reshape labels from [batch_size * num_classes] to [batch_size, num_classes]
        batch_size = mf_logits.size(0)
        y_mf = batch.y_mf.view(batch_size, -1)
        y_bp = batch.y_bp.view(batch_size, -1)
        y_cc = batch.y_cc.view(batch_size, -1)
        
        loss_mf = criterion_mf(mf_logits, y_mf)
        loss_bp = criterion_bp(bp_logits, y_bp)
        loss_cc = criterion_cc(cc_logits, y_cc)
        
        loss = loss_mf + loss_bp + loss_cc
        
        metrics_tracker.update(mf_logits, bp_logits, cc_logits, y_mf, y_bp, y_cc)
        
        total_loss += loss.item()
        num_batches += 1
        
        # Aggressive memory clearing
        del mf_logits, bp_logits, cc_logits, y_mf, y_bp, y_cc, loss_mf, loss_bp, loss_cc, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    metrics = metrics_tracker.compute()
    metrics['loss'] = total_loss / num_batches
    
    return metrics
    
def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)

# %% [markdown]
# ## 7. Main Training Loop

# %%
# Set random seeds for reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %%
# Load datasets
print("\n" + "=" * 60)
print("Loading Data")
print("=" * 60)

train_dataset = ProteinGODataset(GRAPHS_DIR, ANNOTATION_FILE, split='train', seed=SEED)
val_dataset = ProteinGODataset(GRAPHS_DIR, ANNOTATION_FILE, split='val', seed=SEED)
test_dataset = ProteinGODataset(GRAPHS_DIR, ANNOTATION_FILE, split='test', seed=SEED)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"\nTrain: {len(train_dataset)} samples")
print(f"Val: {len(val_dataset)} samples")
print(f"Test: {len(test_dataset)} samples")

# %%
# Get class counts
num_mf = train_dataset.num_mf
num_bp = train_dataset.num_bp
num_cc = train_dataset.num_cc
print(f"\nClass counts: MF={num_mf}, BP={num_bp}, CC={num_cc}")

# Compute class weights
print("Computing class weights...")
mf_weights, bp_weights, cc_weights = train_dataset.compute_class_weights()

# Clip extreme weights
max_weight = 100.0
mf_weights = torch.clamp(mf_weights, max=max_weight).to(device)
bp_weights = torch.clamp(bp_weights, max=max_weight).to(device)
cc_weights = torch.clamp(cc_weights, max=max_weight).to(device)

# %%
# Initialize model
print("\n" + "=" * 60)
print("Initializing Model")
print("=" * 60)

model = ProteinGNN(
    input_dim=20,
    hidden_dim=HIDDEN_DIM,
    num_mf_classes=num_mf,
    num_bp_classes=num_bp,
    num_cc_classes=num_cc,
    num_gat_heads=GAT_HEADS,
    dropout=DROPOUT
).to(device)

print(f"Trainable parameters: {count_parameters(model):,}")

# Loss functions with class weights
criterion_mf = nn.BCEWithLogitsLoss(pos_weight=mf_weights)
criterion_bp = nn.BCEWithLogitsLoss(pos_weight=bp_weights)
criterion_cc = nn.BCEWithLogitsLoss(pos_weight=cc_weights)

# Optimizer
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# Scheduler
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=SCHEDULER_PATIENCE, verbose=True)

# Metrics tracker
metrics_tracker = MetricsTracker()

# %%
# Training loop
print("\n" + "=" * 60)
print(f"Starting Training for {EPOCHS} epochs")
print("=" * 60)

history = {'train': [], 'val': []}
best_val_fmax = 0.0
patience_counter = 0

for epoch in range(1, EPOCHS + 1):
    epoch_start = time.time()
    
    print(f"\n{'='*60}")
    print(f"Epoch {epoch}/{EPOCHS}")
    print(f"{'='*60}")
    
    # Train
    train_metrics = train_epoch(
        model, train_loader, optimizer,
        criterion_mf, criterion_bp, criterion_cc,
        device, metrics_tracker, GRADIENT_ACCUMULATION_STEPS
    )
    history['train'].append(train_metrics)
    
    # Validate
    val_metrics = evaluate(
        model, val_loader,
        criterion_mf, criterion_bp, criterion_cc,
        device, metrics_tracker, desc="Validation"
    )
    history['val'].append(val_metrics)
    
    epoch_time = time.time() - epoch_start
    
    # Update scheduler
    scheduler.step(val_metrics['avg_fmax'])
    
    # Print detailed epoch summary
    print(f"\nEpoch {epoch} completed in {epoch_time:.1f}s")
    print(f"\nTraining Metrics:")
    print(f"  Loss:      {train_metrics['loss']:.4f}")
    print(f"  Avg AUPRC: {train_metrics['avg_auprc']:.4f}")
    print(f"  Avg Fmax:  {train_metrics['avg_fmax']:.4f}")
    print(f"  MF  - AUPRC: {train_metrics['mf_auprc']:.4f}, Fmax: {train_metrics['mf_fmax']:.4f}")
    print(f"  BP  - AUPRC: {train_metrics['bp_auprc']:.4f}, Fmax: {train_metrics['bp_fmax']:.4f}")
    print(f"  CC  - AUPRC: {train_metrics['cc_auprc']:.4f}, Fmax: {train_metrics['cc_fmax']:.4f}")
    
    print(f"\nValidation Metrics:")
    print(f"  Loss:      {val_metrics['loss']:.4f}")
    print(f"  Avg AUPRC: {val_metrics['avg_auprc']:.4f}")
    print(f"  Avg Fmax:  {val_metrics['avg_fmax']:.4f}")
    print(f"  MF  - AUPRC: {val_metrics['mf_auprc']:.4f}, Fmax: {val_metrics['mf_fmax']:.4f}")
    print(f"  BP  - AUPRC: {val_metrics['bp_auprc']:.4f}, Fmax: {val_metrics['bp_fmax']:.4f}")
    print(f"  CC  - AUPRC: {val_metrics['cc_auprc']:.4f}, Fmax: {val_metrics['cc_fmax']:.4f}")
    
    # Check for improvement
    if val_metrics['avg_fmax'] > best_val_fmax:
        best_val_fmax = val_metrics['avg_fmax']
        patience_counter = 0
        
        save_checkpoint(model, optimizer, epoch, val_metrics, os.path.join(OUTPUT_DIR, 'best_model.pt'))
        print(f"\n  *** New best model saved! Avg Fmax: {best_val_fmax:.4f} ***")
    else:
        patience_counter += 1
        print(f"\n  No improvement. Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
    
    # Save latest checkpoint
    save_checkpoint(model, optimizer, epoch, val_metrics, os.path.join(OUTPUT_DIR, 'latest_model.pt'))
    
    # Clear GPU cache after epoch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Early stopping
    if patience_counter >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping triggered after {epoch} epochs")
        break

# Save training history
with open(os.path.join(OUTPUT_DIR, 'history.json'), 'w') as f:
    json.dump(history, f, indent=2)

# %% [markdown]
# ## 8. Final Evaluation on Test Set

# %%
print("\n" + "=" * 60)
print("Final Evaluation on Test Set")
print("=" * 60)

# Load best model
best_checkpoint = torch.load(os.path.join(OUTPUT_DIR, 'best_model.pt'), weights_only=False)
model.load_state_dict(best_checkpoint['model_state_dict'])

test_metrics = evaluate(
    model, test_loader,
    criterion_mf, criterion_bp, criterion_cc,
    device, metrics_tracker, desc="Testing"
)

print(f"\nTest Results:")
print(f"  Overall:")
print(f"    Avg AUPRC: {test_metrics['avg_auprc']:.4f}")
print(f"    Avg Fmax:  {test_metrics['avg_fmax']:.4f}")
print(f"\n  Molecular Function (MF):")
print(f"    AUPRC: {test_metrics['mf_auprc']:.4f}")
print(f"    Fmax:  {test_metrics['mf_fmax']:.4f} (threshold: {test_metrics['mf_threshold']:.2f})")
print(f"\n  Biological Process (BP):")
print(f"    AUPRC: {test_metrics['bp_auprc']:.4f}")
print(f"    Fmax:  {test_metrics['bp_fmax']:.4f} (threshold: {test_metrics['bp_threshold']:.2f})")
print(f"\n  Cellular Component (CC):")
print(f"    AUPRC: {test_metrics['cc_auprc']:.4f}")
print(f"    Fmax:  {test_metrics['cc_fmax']:.4f} (threshold: {test_metrics['cc_threshold']:.2f})")

# Save test results
with open(os.path.join(OUTPUT_DIR, 'test_results.json'), 'w') as f:
    json.dump(test_metrics, f, indent=2)

print(f"\nResults saved to: {OUTPUT_DIR}")
print("=" * 60)

# %% [markdown]
# ## 9. Visualize Training Progress

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Loss plot
axes[0].plot([m['loss'] for m in history['train']], label='Train')
axes[0].plot([m['loss'] for m in history['val']], label='Val')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True)

# AUPRC plot
axes[1].plot([m['avg_auprc'] for m in history['train']], label='Train')
axes[1].plot([m['avg_auprc'] for m in history['val']], label='Val')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Avg AUPRC')
axes[1].set_title('Average AUPRC')
axes[1].legend()
axes[1].grid(True)

# Fmax plot
axes[2].plot([m['avg_fmax'] for m in history['train']], label='Train')
axes[2].plot([m['avg_fmax'] for m in history['val']], label='Val')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Avg Fmax')
axes[2].set_title('Average Fmax')
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 10. Download the Trained Model
# 
# After training, you can download the model from `/kaggle/working/checkpoints/best_model.pt`
# 
# To use this model for inference on your local machine:
# 1. Download `best_model.pt` from the Output section
# 2. Use your local `predict.py` script with the downloaded checkpoint

# %%
# List saved files
print("Saved files:")
for f in os.listdir(OUTPUT_DIR):
    filepath = os.path.join(OUTPUT_DIR, f)
    size = os.path.getsize(filepath) / (1024 * 1024)  # MB
    print(f"  {f}: {size:.2f} MB")
