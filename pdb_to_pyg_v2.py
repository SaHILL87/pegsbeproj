"""
Memory-Efficient PDB to PyTorch Geometric Graph Converter

Key improvements over v1:
1. O(N·k) edge construction using KD-tree (not O(N²) distance matrices)
2. Per-chain graph generation (matches GO annotations exactly)
3. Maximum neighbors limit to prevent edge explosion
4. Memory-safe processing with graph size validation
5. Resumable with progress tracking

Usage:
    python pdb_to_pyg_v2.py --pdb_dir pdbs --output_dir graphs_v2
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

warnings.filterwarnings('ignore')


# =============================================================================
# Constants
# =============================================================================

AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}


# =============================================================================
# Helper Functions
# =============================================================================

def get_residue_features(residue_name: str) -> np.ndarray:
    """Create one-hot encoding for an amino acid."""
    onehot = np.zeros(20, dtype=np.float32)
    if len(residue_name) == 1:
        residue_name = ONE_TO_THREE.get(residue_name, 'ALA')
    idx = AA_TO_IDX.get(residue_name.upper(), 0)  # Default to ALA for unknown
    onehot[idx] = 1.0
    return onehot


def extract_ca_coord(residue) -> Optional[np.ndarray]:
    """Extract Cα coordinates from a residue."""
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
    Build edges using KD-tree for O(N·k) complexity.
    
    This is the KEY improvement - no full distance matrix computation.
    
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
    # query_ball_point returns indices of points within distance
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
    # Node features: N x 20 x 4 bytes (float32)
    node_mem = num_nodes * 20 * 4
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
    Process a single chain into a PyG Data object.
    
    Args:
        chain: BioPython Chain object
        pdb_id: PDB identifier
        chain_id: Chain identifier (A, B, C, etc.)
        threshold: Distance threshold for edges
        max_neighbors: Maximum neighbors per node
        min_nodes: Minimum residues required
        max_nodes: Maximum residues allowed
        
    Returns:
        PyG Data object or None if invalid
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
        features.append(get_residue_features(residue.get_resname()))
    
    # Validate size
    n_residues = len(residues)
    if n_residues < min_nodes:
        return None
    if n_residues > max_nodes:
        return None
    
    # Convert to numpy arrays
    coords = np.array(coords, dtype=np.float32)
    features = np.array(features, dtype=np.float32)
    
    # Build edges using KD-tree (O(N·k) complexity)
    edge_index, edge_attr = build_edges_kdtree(coords, threshold, max_neighbors)
    
    # Validate edges
    if edge_index.shape[1] == 0:
        return None
    
    # Create PyG Data object
    # Graph ID matches annotation format: PDB-chain (e.g., "1A2B-A")
    graph_id = f"{pdb_id.upper()}-{chain_id}"
    
    data = Data(
        x=torch.from_numpy(features),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr).unsqueeze(-1),  # [E, 1]
        pos=torch.from_numpy(coords),
        num_nodes=n_residues,
        pdb_id=pdb_id,
        chain_id=chain_id,
        graph_id=graph_id
    )
    
    return data


def process_pdb_file(
    pdb_path: str,
    threshold: float = 8.0,
    max_neighbors: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 2000
) -> List[Dict]:
    """
    Process a PDB file and extract one graph per chain.
    
    Args:
        pdb_path: Path to PDB/CIF file
        threshold: Distance threshold
        max_neighbors: Max neighbors per node
        min_nodes: Min residues per chain
        max_nodes: Max residues per chain
        
    Returns:
        List of dicts with 'data' and 'graph_id' keys
    """
    results = []
    
    try:
        pdb_path = Path(pdb_path)
        pdb_id = pdb_path.stem.upper()
        
        # Choose parser based on file type
        if pdb_path.suffix.lower() == '.cif':
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        
        structure = parser.get_structure(pdb_id, str(pdb_path))
        
        # Process each chain separately
        for model in structure:
            for chain in model:
                chain_id = chain.id
                
                # Skip empty chain IDs
                if not chain_id or chain_id.strip() == '':
                    chain_id = 'A'
                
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
                    results.append({
                        'data': data,
                        'graph_id': data.graph_id,
                        'num_nodes': data.num_nodes,
                        'num_edges': data.edge_index.shape[1]
                    })
                    
            # Only process first model (usually sufficient)
            break
            
    except Exception as e:
        pass  # Silent failure, will be counted in statistics
    
    return results


def process_single_file_wrapper(args):
    """Wrapper for multiprocessing."""
    pdb_path, threshold, max_neighbors, min_nodes, max_nodes = args
    return process_pdb_file(pdb_path, threshold, max_neighbors, min_nodes, max_nodes)


# =============================================================================
# Progress Tracking
# =============================================================================

def load_progress(output_dir: Path) -> Tuple[set, dict]:
    """Load processing progress."""
    progress_file = output_dir / 'progress.json'
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            data = json.load(f)
            return set(data.get('processed_files', [])), data.get('stats', {})
    return set(), {}


def save_progress(output_dir: Path, processed_files: set, stats: dict):
    """Save processing progress."""
    progress_file = output_dir / 'progress.json'
    with open(progress_file, 'w') as f:
        json.dump({
            'processed_files': list(processed_files),
            'stats': stats
        }, f, indent=2)


# =============================================================================
# Main Conversion Function
# =============================================================================

def convert_pdb_folder(
    pdb_dir: str,
    output_dir: str,
    threshold: float = 8.0,
    max_neighbors: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 2000,
    num_workers: int = 4,
    batch_size: int = 100
):
    """
    Convert all PDB files to PyG graphs (one graph per chain).
    
    Memory-efficient and resumable.
    """
    pdb_dir = Path(pdb_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all PDB files
    pdb_files = list(pdb_dir.glob('*.pdb')) + list(pdb_dir.glob('*.cif'))
    pdb_files.extend(list(pdb_dir.glob('*.PDB')))
    pdb_files.extend(list(pdb_dir.glob('*.CIF')))
    pdb_files.extend(list(pdb_dir.glob('*.ent')))
    pdb_files.extend(list(pdb_dir.glob('*.ent.gz')))
    
    # Deduplicate
    pdb_files = list(set(pdb_files))
    
    print(f"Found {len(pdb_files)} PDB/CIF files")
    
    if len(pdb_files) == 0:
        print("No PDB files found!")
        return
    
    # Load progress
    processed_files, stats = load_progress(output_dir)
    if processed_files:
        print(f"Resuming: {len(processed_files)} files already processed")
    
    # Filter unprocessed files
    pdb_files_to_process = [f for f in pdb_files if f.name not in processed_files]
    print(f"Files to process: {len(pdb_files_to_process)}")
    
    if len(pdb_files_to_process) == 0:
        print("All files already processed!")
        return
    
    # Initialize statistics
    if not stats:
        stats = {
            'total_files': 0,
            'total_graphs': 0,
            'total_nodes': 0,
            'total_edges': 0,
            'failed_files': 0,
            'skipped_chains': 0
        }
    
    # Process files
    current_batch = []
    batch_num = len(list(output_dir.glob('graphs_batch_*.pt')))
    
    args_list = [
        (str(pdb), threshold, max_neighbors, min_nodes, max_nodes) 
        for pdb in pdb_files_to_process
    ]
    
    print(f"\nProcessing with {num_workers} workers...")
    print(f"Settings: threshold={threshold}Å, max_neighbors={max_neighbors}")
    print(f"Size limits: {min_nodes} - {max_nodes} nodes")
    
    # Graph ID to file mapping
    graph_index = {}
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_single_file_wrapper, args): args[0] 
            for args in args_list
        }
        
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Converting")
        
        for future in pbar:
            pdb_path = futures[future]
            pdb_name = Path(pdb_path).name
            
            try:
                results = future.result()
                
                if results:
                    for result in results:
                        current_batch.append(result['data'])
                        graph_index[result['graph_id']] = {
                            'batch': batch_num,
                            'num_nodes': result['num_nodes'],
                            'num_edges': result['num_edges']
                        }
                        stats['total_graphs'] += 1
                        stats['total_nodes'] += result['num_nodes']
                        stats['total_edges'] += result['num_edges']
                    
                    processed_files.add(pdb_name)
                    stats['total_files'] += 1
                else:
                    stats['failed_files'] += 1
                
                # Save batch when full
                if len(current_batch) >= batch_size:
                    batch_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
                    torch.save(current_batch, batch_path)
                    batch_num += 1
                    current_batch = []
                    save_progress(output_dir, processed_files, stats)
                    
                pbar.set_postfix({
                    'graphs': stats['total_graphs'],
                    'failed': stats['failed_files']
                })
                
            except Exception as e:
                stats['failed_files'] += 1
    
    # Save remaining graphs
    if current_batch:
        batch_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
        torch.save(current_batch, batch_path)
        print(f"\nSaved final batch with {len(current_batch)} graphs")
    
    # Save final progress and index
    save_progress(output_dir, processed_files, stats)
    
    # Save graph index
    with open(output_dir / 'graph_index.json', 'w') as f:
        json.dump(graph_index, f, indent=2)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Conversion Complete!")
    print(f"{'='*60}")
    print(f"PDB files processed: {stats['total_files']}")
    print(f"Total graphs created: {stats['total_graphs']}")
    print(f"Total nodes: {stats['total_nodes']:,}")
    print(f"Total edges: {stats['total_edges']:,}")
    print(f"Failed files: {stats['failed_files']}")
    print(f"Avg nodes/graph: {stats['total_nodes'] / max(1, stats['total_graphs']):.1f}")
    print(f"Avg edges/graph: {stats['total_edges'] / max(1, stats['total_graphs']):.1f}")
    print(f"Output directory: {output_dir}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Convert PDB files to PyTorch Geometric graphs (memory-efficient)'
    )
    parser.add_argument('--pdb_dir', type=str, default='pdbs',
                        help='Directory containing PDB files')
    parser.add_argument('--output_dir', type=str, default='graphs_v2',
                        help='Output directory for .pt files')
    parser.add_argument('--threshold', type=float, default=8.0,
                        help='Distance threshold in Angstroms (default: 8.0)')
    parser.add_argument('--max_neighbors', type=int, default=20,
                        help='Maximum neighbors per node (default: 20)')
    parser.add_argument('--min_nodes', type=int, default=10,
                        help='Minimum nodes per graph (default: 10)')
    parser.add_argument('--max_nodes', type=int, default=2000,
                        help='Maximum nodes per graph (default: 2000)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of parallel workers (default: 4)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Graphs per batch file (default: 100)')
    
    args = parser.parse_args()
    
    convert_pdb_folder(
        pdb_dir=args.pdb_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        max_neighbors=args.max_neighbors,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        num_workers=args.num_workers,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()
