"""
PDB to PyTorch Geometric Graph Converter - Version 4 (v4)

DIFFERENCES FROM V2:
====================
Node features: 28-dim (20 one-hot + 8 physicochemical) instead of 20-dim one-hot
Everything else IDENTICAL: same edges, same thresholds, same graph IDs

This script regenerates graphs with enriched node features for v4 experiments.

Usage:
    python pdb_to_pyg_v4.py --pdb_dir pdbs --output_dir output/graphs_v4
"""

import os
import argparse
import json
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from tqdm import tqdm

# Import v4 feature encoder
from residue_features import ResidueFeatureEncoder

warnings.filterwarnings('ignore')


# =============================================================================
# Constants (IDENTICAL TO V2)
# =============================================================================

AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]

ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

# Initialize v4 feature encoder (GLOBAL)
FEATURE_ENCODER = ResidueFeatureEncoder()


# =============================================================================
# Helper Functions
# =============================================================================

def get_residue_features_v4(residue_name: str) -> np.ndarray:
    """
    Create 28-dim feature vector with physicochemical properties.
    
    CHANGE FROM V2: Returns 28-dim instead of 20-dim.
    Uses ResidueFeatureEncoder for physicochemical properties.
    """
    if len(residue_name) == 1:
        residue_name = ONE_TO_THREE.get(residue_name, 'ALA')
    
    # Encode with physicochemical properties
    return FEATURE_ENCODER.encode(residue_name.upper())


def extract_ca_coord(residue) -> Optional[np.ndarray]:
    """Extract Cα coordinates from a residue (IDENTICAL TO V2)."""
    try:
        if 'CA' in residue:
            return residue['CA'].get_coord()
    except Exception:
        pass
    return None


def build_edges_kdtree(
    coords: np.ndarray,
    threshold: float,
    max_neighbors: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build edges using KD-tree for O(N·k) complexity (IDENTICAL TO V2).
    
    Args:
        coords: [N, 3] array of Cα coordinates
        threshold: Distance threshold in Angstroms
        max_neighbors: Maximum number of neighbors per node
        
    Returns:
        edge_index: [2, E] array of edges
        edge_attr: [E] array of distances
    """
    n_nodes = len(coords)
    
    # Build KD-tree for efficient nearest neighbor search
    tree = cKDTree(coords)
    
    # Find neighbors within threshold
    edges_src = []
    edges_dst = []
    distances = []
    
    for i in range(n_nodes):
        # Get all neighbors within threshold
        neighbors = tree.query_ball_point(coords[i], r=threshold)
        
        # Remove self-loop
        neighbors = [j for j in neighbors if j != i]
        
        # Limit to max_neighbors (keep closest ones)
        if len(neighbors) > max_neighbors:
            # Calculate distances to neighbors
            neighbor_dists = [np.linalg.norm(coords[i] - coords[j]) for j in neighbors]
            # Sort by distance and keep closest
            sorted_indices = np.argsort(neighbor_dists)[:max_neighbors]
            neighbors = [neighbors[idx] for idx in sorted_indices]
            neighbor_dists = [neighbor_dists[idx] for idx in sorted_indices]
        else:
            neighbor_dists = [np.linalg.norm(coords[i] - coords[j]) for j in neighbors]
        
        # Add edges (both directions for undirected graph)
        for j, dist in zip(neighbors, neighbor_dists):
            edges_src.append(i)
            edges_dst.append(j)
            distances.append(dist)
    
    edge_index = np.array([edges_src, edges_dst], dtype=np.int64)
    edge_attr = np.array(distances, dtype=np.float32)
    
    return edge_index, edge_attr


def estimate_graph_memory(num_nodes: int, num_edges: int) -> float:
    """Estimate memory usage of a graph in MB."""
    # Node features: N x 28 x 4 bytes (float32) - UPDATED FOR V4
    node_mem = num_nodes * 28 * 4
    # Edge index: 2 x E x 8 bytes (int64)
    edge_mem = 2 * num_edges * 8
    # Edge attr: E x 4 bytes (float32)
    edge_attr_mem = num_edges * 4
    # Coordinates: N x 3 x 4 bytes
    coord_mem = num_nodes * 3 * 4
    
    total_bytes = node_mem + edge_mem + edge_attr_mem + coord_mem
    return total_bytes / (1024 * 1024)  # Convert to MB


# =============================================================================
# Main Graph Construction
# =============================================================================

def process_chain(
    chain,
    pdb_id: str,
    chain_id: str,
    threshold: float,
    max_neighbors: int,
    min_nodes: int,
    max_nodes: int
) -> Optional[Data]:
    """
    Process a single chain into a PyG Data object with v4 features.
    
    IDENTICAL TO V2 except uses get_residue_features_v4().
    """
    # Collect valid residues (standard amino acids with Cα)
    residues = []
    coords = []
    features = []
    
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
            
        ca_coord = extract_ca_coord(residue)
        if ca_coord is None:
            continue
            
        residues.append(residue)
        coords.append(ca_coord)
        # V4 CHANGE: Use 28-dim features instead of 20-dim
        features.append(get_residue_features_v4(residue.get_resname()))
    
    # Validate size
    n_residues = len(residues)
    if n_residues < min_nodes:
        return None
    if n_residues > max_nodes:
        return None
    
    # Convert to arrays
    coords = np.array(coords, dtype=np.float32)
    features = np.array(features, dtype=np.float32)
    
    # Build edges (IDENTICAL TO V2)
    edge_index, edge_attr = build_edges_kdtree(
        coords=coords,
        threshold=threshold,
        max_neighbors=max_neighbors
    )
    
    # Validate edge count
    n_edges = edge_index.shape[1]
    if n_edges == 0:
        return None
    
    # Create PyG Data object
    data = Data(
        x=torch.from_numpy(features),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr).unsqueeze(-1),
        pos=torch.from_numpy(coords),
        num_nodes=n_residues
    )
    
    # Store metadata
    data.pdb_id = pdb_id
    data.chain_id = chain_id
    data.graph_id = f"{pdb_id}-{chain_id}"
    
    return data


def process_pdb_file(
    pdb_path: str,
    threshold: float,
    max_neighbors: int,
    min_nodes: int,
    max_nodes: int
) -> List[Data]:
    """
    Process a PDB file and return all valid chain graphs (IDENTICAL TO V2).
    """
    pdb_id = Path(pdb_path).stem.split('.')[0].upper()
    
    # Choose parser
    if pdb_path.endswith('.cif'):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    
    try:
        structure = parser.get_structure(pdb_id, pdb_path)
    except Exception:
        return []
    
    graphs = []
    
    # Process each chain
    for model in structure:
        for chain in model:
            chain_id = chain.get_id()
            
            data = process_chain(
                chain=chain,
                pdb_id=pdb_id,
                chain_id=chain_id,
                threshold=threshold,
                max_neighbors=max_neighbors,
                min_nodes=min_nodes,
                max_nodes=max_nodes
            )
            
            if data is not None:
                graphs.append(data)
    
    return graphs


# =============================================================================
# Batch Processing
# =============================================================================

def save_graph_batch(
    graphs: List[Data],
    output_dir: Path,
    batch_idx: int,
    batch_size: int = 100
) -> Dict[str, Tuple[int, int]]:
    """
    Save a batch of graphs to disk (IDENTICAL TO V2).
    
    Returns:
        Mapping of graph_id -> (batch_file_idx, index_in_batch)
    """
    batch_file = output_dir / f"graphs_batch_{batch_idx:04d}.pt"
    torch.save(graphs, batch_file)
    
    # Create index mapping
    index_map = {}
    for local_idx, data in enumerate(graphs):
        index_map[data.graph_id] = (batch_idx, local_idx)
    
    return index_map


def convert_pdb_to_graphs_v4(
    pdb_dir: str,
    output_dir: str,
    threshold: float = 10.0,
    max_neighbors: int = 30,
    min_nodes: int = 10,
    max_nodes: int = 1000,
    batch_size: int = 100,
    num_workers: int = 4,
    resume: bool = True
):
    """
    Convert all PDB files to graphs with v4 features (28-dim).
    
    All parameters IDENTICAL TO V2 except output goes to graphs_v4/.
    """
    pdb_path = Path(pdb_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("PDB to PyG Graph Converter - Version 4")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  PDB directory: {pdb_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Distance threshold: {threshold} Å")
    print(f"  Max neighbors: {max_neighbors}")
    print(f"  Node range: [{min_nodes}, {max_nodes}]")
    print(f"  Batch size: {batch_size}")
    print(f"  Workers: {num_workers}")
    print(f"  Node feature dim: 28 (v4 physicochemical) <-- CHANGED FROM V2")
    
    # Find PDB files
    pdb_files = list(pdb_path.glob("*.pdb")) + list(pdb_path.glob("*.cif"))
    print(f"\nFound {len(pdb_files)} PDB files")
    
    if len(pdb_files) == 0:
        print("No PDB files found!")
        return
    
    # Resume logic
    progress_file = output_path / "progress.json"
    processed_files = set()
    
    if resume and progress_file.exists():
        with open(progress_file, 'r') as f:
            progress = json.load(f)
            processed_files = set(progress.get('processed_files', []))
        print(f"Resuming: {len(processed_files)} files already processed")
    
    # Filter unprocessed files
    remaining_files = [f for f in pdb_files if str(f) not in processed_files]
    print(f"Processing {len(remaining_files)} files...")
    
    # Process files in parallel
    all_graphs = []
    graph_index = {}
    batch_idx = 0
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_pdb_file,
                str(pdb_file),
                threshold,
                max_neighbors,
                min_nodes,
                max_nodes
            ): pdb_file
            for pdb_file in remaining_files
        }
        
        with tqdm(total=len(remaining_files), desc="Converting PDBs") as pbar:
            for future in as_completed(futures):
                pdb_file = futures[future]
                
                try:
                    graphs = future.result()
                    all_graphs.extend(graphs)
                    
                    # Save batch if full
                    if len(all_graphs) >= batch_size:
                        batch_index = save_graph_batch(
                            all_graphs[:batch_size],
                            output_path,
                            batch_idx,
                            batch_size
                        )
                        graph_index.update(batch_index)
                        all_graphs = all_graphs[batch_size:]
                        batch_idx += 1
                    
                    # Update progress
                    processed_files.add(str(pdb_file))
                    
                except Exception as e:
                    print(f"\nError processing {pdb_file}: {e}")
                
                pbar.update(1)
    
    # Save remaining graphs
    if len(all_graphs) > 0:
        batch_index = save_graph_batch(
            all_graphs,
            output_path,
            batch_idx,
            batch_size
        )
        graph_index.update(batch_index)
    
    # Save graph index
    index_file = output_path / "graph_index.json"
    with open(index_file, 'w') as f:
        json.dump({
            'graph_locations': graph_index,
            'num_batches': batch_idx + 1,
            'batch_size': batch_size,
            'feature_dim': 28,
            'version': 'v4'
        }, f, indent=2)
    
    # Save progress
    with open(progress_file, 'w') as f:
        json.dump({
            'processed_files': list(processed_files),
            'total_graphs': len(graph_index)
        }, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("Conversion Complete!")
    print("="*70)
    print(f"Total graphs generated: {len(graph_index)}")
    print(f"Saved in {batch_idx + 1} batch files")
    print(f"Graph index: {index_file}")
    print(f"Feature dimension: 28 (20 one-hot + 8 physicochemical)")
    
    # Statistics
    if len(graph_index) > 0:
        # Load one graph for stats
        first_batch = torch.load(output_path / "graphs_batch_0000.pt")
        sample = first_batch[0]
        print(f"\nSample graph statistics:")
        print(f"  Graph ID: {sample.graph_id}")
        print(f"  Nodes: {sample.num_nodes}")
        print(f"  Edges: {sample.edge_index.shape[1]}")
        print(f"  Node features shape: {sample.x.shape} (expected: [N, 28])")
        print(f"  Edge features shape: {sample.edge_attr.shape}")


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert PDB files to PyG graphs with v4 physicochemical features'
    )
    parser.add_argument('--pdb-dir', type=str, default='pdbs',
                        help='Directory containing PDB files')
    parser.add_argument('--output-dir', type=str, default='output/graphs_v4',
                        help='Output directory for graphs (default: output/graphs_v4)')
    parser.add_argument('--threshold', type=float, default=10.0,
                        help='Distance threshold in Angstroms (SAME AS V2)')
    parser.add_argument('--max-neighbors', type=int, default=30,
                        help='Maximum neighbors per node (SAME AS V2)')
    parser.add_argument('--min-nodes', type=int, default=10,
                        help='Minimum nodes per graph (SAME AS V2)')
    parser.add_argument('--max-nodes', type=int, default=1000,
                        help='Maximum nodes per graph (SAME AS V2)')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Graphs per batch file (SAME AS V2)')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of parallel workers')
    parser.add_argument('--no-resume', action='store_true',
                        help='Start from scratch (ignore progress)')
    
    args = parser.parse_args()
    
    convert_pdb_to_graphs_v4(
        pdb_dir=args.pdb_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        max_neighbors=args.max_neighbors,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        batch_size=args.batch_size,
        num_workers=args.workers,
        resume=not args.no_resume
    )
