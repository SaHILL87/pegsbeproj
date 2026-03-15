"""
Convert V2 Graphs to V4 Features

This script converts existing v2 graphs (20-dim one-hot) to v4 graphs (28-dim physicochemical)
WITHOUT re-parsing PDB files.

How it works:
1. Load each v2 graph batch
2. Expand node features from 20-dim to 28-dim by adding physicochemical properties
3. Save as v4 graph batch

This preserves:
- Same edge_index
- Same edge_attr
- Same graph_id
- Same graph structure

Only data.x changes from [N, 20] to [N, 28].

Usage:
    python convert_v2_to_v4.py --input-dir output/graphs --output-dir output/graphs_v4
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List

from residue_features import ResidueFeatureEncoder


# Standard amino acids (must match pdb_to_pyg_v2.py order)
AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]


def onehot_to_residue(onehot: torch.Tensor) -> str:
    """Convert one-hot encoding back to amino acid name."""
    idx = onehot.argmax().item()
    if idx < len(AMINO_ACIDS):
        return AMINO_ACIDS[idx]
    return 'ALA'  # Default for unknown


def expand_node_features(x: torch.Tensor, encoder: ResidueFeatureEncoder) -> torch.Tensor:
    """
    Expand node features from 20-dim one-hot to 28-dim physicochemical.
    
    Args:
        x: [N, 20] one-hot encoded node features
        encoder: ResidueFeatureEncoder instance
    
    Returns:
        [N, 28] expanded features
    """
    num_nodes = x.shape[0]
    expanded = np.zeros((num_nodes, 28), dtype=np.float32)
    
    for i in range(num_nodes):
        # Get amino acid from one-hot
        residue = onehot_to_residue(x[i])
        # Encode with physicochemical properties
        expanded[i] = encoder.encode(residue)
    
    return torch.from_numpy(expanded)


def convert_batch(
    input_file: Path,
    output_file: Path,
    encoder: ResidueFeatureEncoder
) -> int:
    """
    Convert a single batch file from v2 to v4.
    
    Returns:
        Number of graphs converted
    """
    # Load v2 graphs
    graphs = torch.load(input_file, weights_only=False)
    
    # Convert each graph
    converted = []
    for graph in graphs:
        # Expand node features
        graph.x = expand_node_features(graph.x, encoder)
        converted.append(graph)
    
    # Save v4 graphs
    torch.save(converted, output_file)
    
    return len(converted)


def convert_v2_to_v4(
    input_dir: str,
    output_dir: str
):
    """
    Convert all v2 graph batches to v4.
    
    Args:
        input_dir: Directory containing v2 graph batches
        output_dir: Output directory for v4 graphs
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("Convert V2 Graphs to V4 Features")
    print("=" * 70)
    print(f"\nInput directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Feature expansion: 20-dim -> 28-dim")
    
    # Initialize encoder
    encoder = ResidueFeatureEncoder()
    
    # Find all batch files
    batch_files = sorted(input_path.glob("graphs_batch_*.pt"))
    
    if not batch_files:
        print(f"\nERROR: No batch files found in {input_dir}")
        print("Expected files like: graphs_batch_0000.pt")
        return
    
    print(f"\nFound {len(batch_files)} batch files to convert")
    
    # Convert each batch
    total_graphs = 0
    graph_locations = {}
    
    for batch_idx, batch_file in enumerate(tqdm(batch_files, desc="Converting batches")):
        # Output file with same name
        output_file = output_path / batch_file.name
        
        # Load, convert, save
        graphs = torch.load(batch_file, weights_only=False)
        
        converted = []
        for local_idx, graph in enumerate(graphs):
            # Expand node features
            graph.x = expand_node_features(graph.x, encoder)
            converted.append(graph)
            
            # Track location
            graph_id = graph.graph_id if hasattr(graph, 'graph_id') else f"unknown_{batch_idx}_{local_idx}"
            graph_locations[graph_id] = [batch_idx, local_idx]
        
        # Save
        torch.save(converted, output_file)
        total_graphs += len(converted)
    
    # Create v4 graph index
    index_file = output_path / "graph_index.json"
    index_data = {
        'graph_locations': graph_locations,
        'num_batches': len(batch_files),
        'batch_size': 100,
        'feature_dim': 28,
        'version': 'v4',
        'converted_from': str(input_dir)
    }
    
    with open(index_file, 'w') as f:
        json.dump(index_data, f, indent=2)
    
    # Copy progress.json if exists
    progress_file = input_path / "progress.json"
    if progress_file.exists():
        import shutil
        shutil.copy(progress_file, output_path / "progress.json")
    
    # Verify conversion
    print("\n" + "=" * 70)
    print("Conversion Complete!")
    print("=" * 70)
    print(f"Total graphs converted: {total_graphs}")
    print(f"Output directory: {output_path}")
    print(f"Graph index: {index_file}")
    
    # Verify a sample graph
    print("\nVerifying conversion...")
    sample_batch = torch.load(output_path / "graphs_batch_0000.pt", weights_only=False)
    sample_graph = sample_batch[0]
    
    print(f"  Sample graph ID: {sample_graph.graph_id}")
    print(f"  Node features shape: {sample_graph.x.shape}")
    print(f"  Expected: [N, 28]")
    print(f"  Edge index shape: {sample_graph.edge_index.shape}")
    print(f"  Edge attr shape: {sample_graph.edge_attr.shape}")
    
    if sample_graph.x.shape[1] == 28:
        print("\n  V4 feature dimension verified!")
    else:
        print(f"\n  ERROR: Feature dimension is {sample_graph.x.shape[1]}, expected 28")
    
    # Show sample features
    print("\n  Sample node features (first node):")
    print(f"    One-hot part: {sample_graph.x[0, :20].numpy()}")
    print(f"    Physicochemical: {sample_graph.x[0, 20:].numpy()}")
    
    print("\nReady for v4 training!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert V2 graphs to V4 features')
    parser.add_argument('--input-dir', type=str, default='output/graphs',
                        help='Directory containing v2 graph batches')
    parser.add_argument('--output-dir', type=str, default='output/graphs_v4',
                        help='Output directory for v4 graphs')
    
    args = parser.parse_args()
    
    convert_v2_to_v4(
        input_dir=args.input_dir,
        output_dir=args.output_dir
    )
