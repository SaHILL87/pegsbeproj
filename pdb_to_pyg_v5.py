"""
PDB to PyG Graph Converter - v5 (Pretrained Embeddings)

Regenerates graphs using pre-extracted ESM-2 embeddings as node features.

Key Changes from v2:
1. Node features: ESM-2 embeddings (1280-dim) instead of one-hot (20-dim)
2. Graph topology: UNCHANGED (same edges, same node ordering)
3. Edge features: UNCHANGED
4. Graph IDs: UNCHANGED (must match exactly for dataset loading)

The embedding dimension is kept at 1280 (raw ESM-2 output).
Projection to 128/256 dims happens in the model, not here.

Usage:
    python pdb_to_pyg_v5.py --pdb_dir output/pdbs_subset --embedding_dir output_v5/embeddings --output_dir output_v5/graphs_v5
"""

import os
import json
import argparse
import warnings
from pathlib import Path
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
# Constants (MUST match v2 exactly)
# =============================================================================

AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


# =============================================================================
# Helper Functions (identical to v2)
# =============================================================================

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
    IDENTICAL to v2 - ensures same graph topology.
    """
    n_nodes = len(coords)
    tree = cKDTree(coords)
    
    edges_src = []
    edges_dst = []
    distances = []
    
    for i in range(n_nodes):
        neighbors = tree.query_ball_point(coords[i], r=threshold)
        neighbors = [j for j in neighbors if j != i]
        
        if len(neighbors) > max_neighbors:
            neighbor_dists = [np.linalg.norm(coords[i] - coords[j]) for j in neighbors]
            sorted_indices = np.argsort(neighbor_dists)[:max_neighbors]
            neighbors = [neighbors[idx] for idx in sorted_indices]
            neighbor_dists = [neighbor_dists[idx] for idx in sorted_indices]
        else:
            neighbor_dists = [np.linalg.norm(coords[i] - coords[j]) for j in neighbors]
        
        for j, dist in zip(neighbors, neighbor_dists):
            edges_src.append(i)
            edges_dst.append(j)
            distances.append(dist)
    
    edge_index = np.array([edges_src, edges_dst], dtype=np.int64)
    edge_attr = np.array(distances, dtype=np.float32)
    
    return edge_index, edge_attr


def process_chain_v5(
    chain,
    pdb_id: str,
    chain_id: str,
    embeddings: torch.Tensor,  # Pre-extracted ESM-2 embeddings
    threshold: float,
    max_neighbors: int,
    min_nodes: int,
    max_nodes: int
) -> Optional[Data]:
    """
    Process a single chain into a PyG Data object with ESM-2 embeddings.
    
    CRITICAL: Node ordering and filtering MUST match v2 exactly!
    """
    # Collect valid residues (same filtering as v2)
    residues = []
    coords = []
    
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        
        ca_coord = extract_ca_coord(residue)
        if ca_coord is None:
            continue
        
        residues.append(residue)
        coords.append(ca_coord)
    
    # Validate size
    n_residues = len(residues)
    if n_residues < min_nodes:
        return None
    if n_residues > max_nodes:
        return None
    
    # CRITICAL: Verify embedding dimension matches number of residues
    if embeddings.shape[0] != n_residues:
        print(f"  [{pdb_id}-{chain_id}] Embedding mismatch: {embeddings.shape[0]} vs {n_residues} residues")
        return None
    
    # Convert coordinates to numpy
    coords = np.array(coords, dtype=np.float32)
    
    # Build edges (IDENTICAL to v2)
    edge_index, edge_attr = build_edges_kdtree(coords, threshold, max_neighbors)
    
    if edge_index.shape[1] == 0:
        return None
    
    # Graph ID (MUST match v2 format exactly)
    graph_id = f"{pdb_id.upper()}-{chain_id}"
    
    # Create Data object with ESM-2 embeddings as node features
    data = Data(
        x=embeddings,  # [N, 1280] instead of [N, 20]
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr).unsqueeze(-1),
        pos=torch.from_numpy(coords),
        num_nodes=n_residues,
        pdb_id=pdb_id,
        chain_id=chain_id,
        graph_id=graph_id
    )
    
    return data


def process_pdb_file_v5(
    pdb_path: str,
    embedding_dir: Path,
    threshold: float = 8.0,
    max_neighbors: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 2000
) -> List[Dict]:
    """
    Process a PDB file and create graphs with ESM-2 embeddings.
    """
    results = []
    
    try:
        pdb_path = Path(pdb_path)
        pdb_id = pdb_path.stem.upper()
        
        # Choose parser
        if pdb_path.suffix.lower() == '.cif':
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        
        structure = parser.get_structure(pdb_id, str(pdb_path))
        
        for model in structure:
            for chain in model:
                chain_id = chain.id
                if not chain_id or chain_id.strip() == '':
                    chain_id = 'A'
                
                graph_id = f"{pdb_id}-{chain_id}"
                
                # Load pre-extracted embeddings
                embedding_file = embedding_dir / f"{graph_id}.pt"
                if not embedding_file.exists():
                    continue  # Skip chains without embeddings
                
                embedding_data = torch.load(embedding_file)
                embeddings = embedding_data['embeddings']  # [N, 1280]
                
                # Process chain with embeddings
                data = process_chain_v5(
                    chain=chain,
                    pdb_id=pdb_id,
                    chain_id=chain_id,
                    embeddings=embeddings,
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
                        'num_edges': data.edge_index.shape[1],
                        'feature_dim': data.x.shape[1]
                    })
            
            break  # Only first model
    
    except Exception as e:
        print(f"Error processing {pdb_path}: {e}")
    
    return results


def convert_to_v5_graphs(
    pdb_dir: str,
    embedding_dir: str,
    output_dir: str,
    threshold: float = 8.0,
    max_neighbors: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 2000,
    batch_size: int = 100
):
    """
    Convert all PDB files to v5 graphs with ESM-2 embeddings.
    """
    pdb_dir = Path(pdb_dir)
    embedding_dir = Path(embedding_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find PDB files
    pdb_files = []
    for ext in ['*.pdb', '*.PDB', '*.cif', '*.CIF', '*.ent']:
        pdb_files.extend(pdb_dir.glob(ext))
    pdb_files = list(set(pdb_files))
    
    print(f"Found {len(pdb_files)} PDB/CIF files")
    
    # Load embedding index
    index_file = embedding_dir / "embedding_index.json"
    if index_file.exists():
        with open(index_file, 'r') as f:
            emb_index = json.load(f)
        available_embeddings = set(emb_index.get('graph_ids', []))
        print(f"Available embeddings: {len(available_embeddings)}")
    else:
        print("WARNING: No embedding index found!")
        available_embeddings = set()
    
    # Process files
    all_graphs = []
    graph_index = {
        'version': 'v5',
        'feature_source': 'esm2_t33_650M_UR50D',
        'feature_dim': 1280,  # Raw ESM-2 dimension
        'edge_threshold': threshold,
        'max_neighbors': max_neighbors,
        'graphs': []
    }
    
    stats = {
        'processed_pdbs': 0,
        'total_chains': 0,
        'skipped_no_embedding': 0,
        'skipped_mismatch': 0
    }
    
    for pdb_path in tqdm(pdb_files, desc="Building v5 graphs"):
        results = process_pdb_file_v5(
            pdb_path=pdb_path,
            embedding_dir=embedding_dir,
            threshold=threshold,
            max_neighbors=max_neighbors,
            min_nodes=min_nodes,
            max_nodes=max_nodes
        )
        
        stats['processed_pdbs'] += 1
        
        for result in results:
            all_graphs.append(result['data'])
            graph_index['graphs'].append({
                'graph_id': result['graph_id'],
                'num_nodes': result['num_nodes'],
                'num_edges': result['num_edges'],
                'feature_dim': result['feature_dim']
            })
            stats['total_chains'] += 1
        
        # Save in batches
        if len(all_graphs) >= batch_size:
            batch_num = len(list(output_dir.glob('graphs_batch_*.pt')))
            batch_file = output_dir / f"graphs_batch_{batch_num:04d}.pt"
            torch.save(all_graphs, batch_file)
            all_graphs = []
    
    # Save remaining graphs
    if all_graphs:
        batch_num = len(list(output_dir.glob('graphs_batch_*.pt')))
        batch_file = output_dir / f"graphs_batch_{batch_num:04d}.pt"
        torch.save(all_graphs, batch_file)
    
    # Save index
    graph_index['stats'] = stats
    with open(output_dir / 'graph_index.json', 'w') as f:
        json.dump(graph_index, f, indent=2)
    
    print(f"\n{'='*60}")
    print("V5 GRAPH GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total graphs: {stats['total_chains']}")
    print(f"Feature dimension: 1280 (raw ESM-2)")
    print(f"Saved to: {output_dir}")
    print(f"\nGraphs have:")
    print(f"  - SAME topology as v2")
    print(f"  - SAME edge features as v2")
    print(f"  - NEW node features: ESM-2 embeddings")


def main():
    parser = argparse.ArgumentParser(description="Generate v5 graphs with ESM-2 embeddings")
    parser.add_argument('--pdb_dir', type=str, default='output/pdbs_subset',
                        help='Directory containing PDB files')
    parser.add_argument('--embedding_dir', type=str, default='output_v5/embeddings',
                        help='Directory containing pre-extracted embeddings')
    parser.add_argument('--output_dir', type=str, default='output_v5/graphs_v5',
                        help='Output directory for v5 graphs')
    parser.add_argument('--threshold', type=float, default=8.0,
                        help='Distance threshold (MUST match v2)')
    parser.add_argument('--max_neighbors', type=int, default=20,
                        help='Max neighbors per node (MUST match v2)')
    parser.add_argument('--min_nodes', type=int, default=10,
                        help='Minimum nodes per graph')
    parser.add_argument('--max_nodes', type=int, default=2000,
                        help='Maximum nodes per graph')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Graphs per batch file')
    
    args = parser.parse_args()
    
    convert_to_v5_graphs(
        pdb_dir=args.pdb_dir,
        embedding_dir=args.embedding_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        max_neighbors=args.max_neighbors,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()
