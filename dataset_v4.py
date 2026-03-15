"""
Dataset for V4 Graphs with 28-dim Physicochemical Features

This module provides dataset classes specifically for v4 graphs
with enriched physicochemical node features.

IDENTICAL to dataset.py except:
- Validates that graphs have 28-dim node features
- Provides v4-specific data loaders

Usage:
    from dataset_v4 import get_v4_dataloaders
    train_loader, val_loader, test_loader, train_dataset = get_v4_dataloaders(
        graphs_dir='output/graphs_v4',
        annotation_file='annotations/nrPDB-GO_2019.06.18_annot.tsv'
    )
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data, Dataset, Batch
from torch.utils.data import DataLoader as TorchDataLoader
from tqdm import tqdm

from go_annotations import GOAnnotationParser
from dataset import custom_collate, ProteinGODataset


# Expected feature dimension for v4
V4_FEATURE_DIM = 28


class V4ProteinGODataset(ProteinGODataset):
    """
    Dataset for v4 protein graphs with 28-dim physicochemical features.
    
    Inherits from ProteinGODataset with additional validation for v4 features.
    """
    
    def __init__(
        self,
        graphs_dir: str,
        annotation_parser: GOAnnotationParser,
        graph_ids: Optional[List[str]] = None,
        transform=None,
        pre_transform=None,
        max_nodes: int = None,
        max_edges: int = None,
        validate_features: bool = True
    ):
        self.validate_features = validate_features
        self._feature_dim_validated = False
        
        super().__init__(
            graphs_dir=graphs_dir,
            annotation_parser=annotation_parser,
            graph_ids=graph_ids,
            transform=transform,
            pre_transform=pre_transform,
            max_nodes=max_nodes,
            max_edges=max_edges
        )
        
        # Validate feature dimension on first load
        if self.validate_features and len(self._graph_locations) > 0:
            self._validate_feature_dim()
    
    def _validate_feature_dim(self):
        """Validate that graphs have 28-dim features."""
        if self._feature_dim_validated:
            return
        
        # Load first graph to check feature dimension
        batch_file, batch_idx, graph_id = self._graph_locations[0]
        
        if batch_file == 'subset':
            graphs = torch.load(self.graphs_dir / 'subset_graphs.pt', weights_only=False)
        else:
            graphs = torch.load(batch_file, weights_only=False)
        
        graph = graphs[batch_idx]
        
        actual_dim = graph.x.shape[1]
        
        if actual_dim != V4_FEATURE_DIM:
            raise ValueError(
                f"V4 dataset expects {V4_FEATURE_DIM}-dim node features, "
                f"but found {actual_dim}-dim features. "
                f"Did you run pdb_to_pyg_v4.py to generate v4 graphs?"
            )
        
        print(f"✓ V4 feature dimension validated: {actual_dim}")
        self._feature_dim_validated = True


def get_v4_dataloaders(
    graphs_dir: str,
    annotation_file: str,
    batch_size: int = 4,
    num_workers: int = 0,
    max_nodes: int = 1000,
    max_edges: int = 20000,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader, V4ProteinGODataset]:
    """
    Create v4 data loaders with train/val/test splits.
    
    IDENTICAL to get_dataloaders() except uses V4ProteinGODataset.
    
    Args:
        graphs_dir: Directory with v4 graph files (28-dim features)
        annotation_file: Path to GO annotation TSV
        batch_size: Batch size
        num_workers: DataLoader workers
        max_nodes: Maximum nodes per graph
        max_edges: Maximum edges per graph
        train_ratio: Training split ratio
        val_ratio: Validation split ratio
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, train_dataset)
    """
    graphs_path = Path(graphs_dir)
    
    # Parse annotations
    parser = GOAnnotationParser(annotation_file)
    
    # Load graph index to get all available graph IDs
    index_file = graphs_path / 'graph_index.json'
    
    if not index_file.exists():
        raise FileNotFoundError(
            f"Graph index not found at {index_file}. "
            f"Run pdb_to_pyg_v4.py first to generate v4 graphs."
        )
    
    with open(index_file, 'r') as f:
        index_data = json.load(f)
    
    # Verify this is v4 data
    version = index_data.get('version', 'unknown')
    feature_dim = index_data.get('feature_dim', 20)
    
    if feature_dim != V4_FEATURE_DIM:
        raise ValueError(
            f"Graph index indicates {feature_dim}-dim features, "
            f"but v4 requires {V4_FEATURE_DIM}-dim. "
            f"Please regenerate graphs with pdb_to_pyg_v4.py"
        )
    
    print(f"Loaded graph index: version={version}, feature_dim={feature_dim}")
    
    # Get graph locations
    if 'graph_locations' in index_data:
        all_graph_ids = list(index_data['graph_locations'].keys())
    else:
        all_graph_ids = list(index_data.keys())
    
    # Filter to graphs with annotations
    annotated_ids = set(parser.get_graph_ids())
    graph_ids = [gid for gid in all_graph_ids if gid in annotated_ids]
    
    print(f"Using graph_index.json: {len(all_graph_ids)} graphs, "
          f"{len(annotated_ids)} annotations, {len(graph_ids)} overlap")
    
    # Split into train/val/test
    random.seed(seed)
    random.shuffle(graph_ids)
    
    n_total = len(graph_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_ids = graph_ids[:n_train]
    val_ids = graph_ids[n_train:n_train + n_val]
    test_ids = graph_ids[n_train + n_val:]
    
    print(f"Total graph IDs: {n_total}")
    print(f"Splits: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    
    # Create datasets
    train_dataset = V4ProteinGODataset(
        graphs_dir=graphs_dir,
        annotation_parser=parser,
        graph_ids=train_ids,
        max_nodes=max_nodes,
        max_edges=max_edges,
        validate_features=True
    )
    
    val_dataset = V4ProteinGODataset(
        graphs_dir=graphs_dir,
        annotation_parser=parser,
        graph_ids=val_ids,
        max_nodes=max_nodes,
        max_edges=max_edges,
        validate_features=False  # Already validated in train
    )
    
    test_dataset = V4ProteinGODataset(
        graphs_dir=graphs_dir,
        annotation_parser=parser,
        graph_ids=test_ids,
        max_nodes=max_nodes,
        max_edges=max_edges,
        validate_features=False
    )
    
    # Create data loaders with custom collate
    train_loader = TorchDataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=custom_collate,
        drop_last=False
    )
    
    val_loader = TorchDataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate,
        drop_last=False
    )
    
    test_loader = TorchDataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader, train_dataset


def test_v4_dataset():
    """Test the v4 dataset module."""
    print("Testing V4 Dataset Module...")
    print(f"Expected feature dimension: {V4_FEATURE_DIM}")
    print("\nTo use:")
    print("  from dataset_v4 import get_v4_dataloaders")
    print("  loaders = get_v4_dataloaders('output/graphs_v4', 'annotations/...')")


if __name__ == '__main__':
    test_v4_dataset()
