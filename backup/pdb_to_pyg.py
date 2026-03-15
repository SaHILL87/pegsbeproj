"""
PDB to PyTorch Geometric Graph Converter (Memory Efficient + Resumable)

Converts PDB files to PyG Data objects with:
- Cα (C-alpha) distance-based edges (8Å threshold)
- Cβ (C-beta) distance-based edges (8Å threshold)  
- One-hot encoded amino acid features (20 standard AAs)
- CUDA acceleration for tensor operations

Features:
- Memory efficient: processes one file at a time
- Resumable: tracks processed files, skips already-done ones
- Progress saved after each batch

Usage:
    python pdb_to_pyg.py --pdb_dir pdbs --output_dir graphs --threshold 8.0 --num_workers 4
"""

import os
import argparse
import torch
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from torch_geometric.data import Data
import warnings
import json

warnings.filterwarnings('ignore')

# Standard 20 amino acids for one-hot encoding
AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# One-letter to three-letter mapping for compatibility
ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}


def get_residue_features(residue_name: str) -> torch.Tensor:
    """Create one-hot encoding for an amino acid."""
    onehot = torch.zeros(20, dtype=torch.float32)
    if len(residue_name) == 1:
        residue_name = ONE_TO_THREE.get(residue_name, 'ALA')
    idx = AA_TO_IDX.get(residue_name.upper(), 0)
    onehot[idx] = 1.0
    return onehot


def extract_coordinates(residue, atom_type='CA'):
    """Extract atom coordinates from a residue."""
    try:
        if atom_type == 'CB':
            if residue.get_resname() == 'GLY':
                if 'CA' in residue:
                    return residue['CA'].get_coord()
            elif 'CB' in residue:
                return residue['CB'].get_coord()
            elif 'CA' in residue:
                return residue['CA'].get_coord()
        else:
            if 'CA' in residue:
                return residue['CA'].get_coord()
    except Exception:
        pass
    return None


def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix."""
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    distances = np.sqrt(np.sum(diff ** 2, axis=-1))
    return distances


def build_edges_from_distances(dist_matrix: np.ndarray, threshold: float) -> tuple:
    """Build edge index and edge attributes from distance matrix."""
    mask = (dist_matrix <= threshold) & (dist_matrix > 0)
    rows, cols = np.where(mask)
    edge_index = np.stack([rows, cols], axis=0)
    edge_attr = dist_matrix[rows, cols]
    return edge_index, edge_attr


def process_pdb_file(pdb_path: str, threshold: float = 8.0) -> dict:
    """Process a single PDB file and convert to PyG Data object."""
    try:
        pdb_path = Path(pdb_path)
        pdb_id = pdb_path.stem
        
        if pdb_path.suffix.lower() == '.cif':
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        
        structure = parser.get_structure(pdb_id, str(pdb_path))
        
        residues = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    if is_aa(residue, standard=True):
                        residues.append(residue)
        
        if len(residues) < 2:
            return None
        
        node_features = []
        ca_coords = []
        cb_coords = []
        valid_indices = []
        
        for i, res in enumerate(residues):
            ca_coord = extract_coordinates(res, 'CA')
            cb_coord = extract_coordinates(res, 'CB')
            
            if ca_coord is not None:
                node_features.append(get_residue_features(res.get_resname()))
                ca_coords.append(ca_coord)
                cb_coords.append(cb_coord if cb_coord is not None else ca_coord)
                valid_indices.append(i)
        
        if len(valid_indices) < 2:
            return None
        
        ca_coords = np.array(ca_coords, dtype=np.float32)
        cb_coords = np.array(cb_coords, dtype=np.float32)
        
        ca_dist_matrix = compute_distance_matrix(ca_coords)
        cb_dist_matrix = compute_distance_matrix(cb_coords)
        
        ca_edge_index, ca_edge_attr = build_edges_from_distances(ca_dist_matrix, threshold)
        cb_edge_index, cb_edge_attr = build_edges_from_distances(cb_dist_matrix, threshold)
        
        # Combine edges
        edge_dict = {}
        
        for i in range(ca_edge_index.shape[1]):
            src, dst = ca_edge_index[0, i], ca_edge_index[1, i]
            key = (src, dst)
            if key not in edge_dict:
                edge_dict[key] = {'ca_dist': ca_edge_attr[i], 'cb_dist': float('inf')}
            else:
                edge_dict[key]['ca_dist'] = min(edge_dict[key]['ca_dist'], ca_edge_attr[i])
        
        for i in range(cb_edge_index.shape[1]):
            src, dst = cb_edge_index[0, i], cb_edge_index[1, i]
            key = (src, dst)
            if key not in edge_dict:
                edge_dict[key] = {'ca_dist': float('inf'), 'cb_dist': cb_edge_attr[i]}
            else:
                edge_dict[key]['cb_dist'] = min(edge_dict[key]['cb_dist'], cb_edge_attr[i])
        
        if len(edge_dict) == 0:
            return None
        
        edge_index_list = []
        edge_attr_list = []
        
        for (src, dst), dists in edge_dict.items():
            edge_index_list.append([src, dst])
            ca_d = dists['ca_dist'] if dists['ca_dist'] != float('inf') else threshold + 1
            cb_d = dists['cb_dist'] if dists['cb_dist'] != float('inf') else threshold + 1
            edge_attr_list.append([ca_d, cb_d])
        
        x = torch.stack(node_features)
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)
        pos_ca = torch.tensor(ca_coords, dtype=torch.float32)
        pos_cb = torch.tensor(cb_coords, dtype=torch.float32)
        
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            pos_ca=pos_ca,
            pos_cb=pos_cb,
            num_nodes=x.size(0),
            pdb_id=pdb_id
        )
        
        return {'data': data, 'pdb_id': pdb_id}
    
    except Exception as e:
        return None


def process_single_file(args):
    """Wrapper for multiprocessing."""
    pdb_path, threshold = args
    return process_pdb_file(pdb_path, threshold)


def load_progress(output_dir: Path) -> set:
    """Load set of already processed PDB IDs."""
    progress_file = output_dir / 'progress.json'
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            data = json.load(f)
            return set(data.get('processed', []))
    return set()


def save_progress(output_dir: Path, processed: set, failed: int):
    """Save progress to allow resuming."""
    progress_file = output_dir / 'progress.json'
    with open(progress_file, 'w') as f:
        json.dump({
            'processed': list(processed),
            'failed': failed,
            'total_processed': len(processed)
        }, f)


def convert_pdb_folder(
    pdb_dir: str,
    output_dir: str,
    threshold: float = 8.0,
    num_workers: int = 4,
    batch_size: int = 100
):
    """
    Convert all PDB files in a directory to PyG graphs.
    Memory efficient and resumable.
    """
    pdb_dir = Path(pdb_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all PDB files
    pdb_files = list(pdb_dir.glob('*.pdb')) + list(pdb_dir.glob('*.cif'))
    print(f"Found {len(pdb_files)} PDB/CIF files")
    
    if len(pdb_files) == 0:
        print("No PDB files found!")
        return
    
    # Load progress (for resuming)
    processed_ids = load_progress(output_dir)
    if processed_ids:
        print(f"Resuming: {len(processed_ids)} files already processed")
    
    # Filter out already processed files
    pdb_files_to_process = [
        f for f in pdb_files 
        if f.stem not in processed_ids
    ]
    
    print(f"Files to process: {len(pdb_files_to_process)}")
    
    if len(pdb_files_to_process) == 0:
        print("All files already processed!")
        return
    
    # Process files in batches
    successful = len(processed_ids)
    failed = 0
    current_batch = []
    batch_num = len(list(output_dir.glob('graphs_batch_*.pt')))
    
    args_list = [(str(pdb), threshold) for pdb in pdb_files_to_process]
    
    print(f"\nProcessing with {num_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_file, args): args[0] for args in args_list}
        
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Converting")
        
        for future in pbar:
            pdb_path = futures[future]
            pdb_id = Path(pdb_path).stem
            
            try:
                result = future.result()
                
                if result is not None:
                    current_batch.append(result['data'])
                    processed_ids.add(pdb_id)
                    successful += 1
                else:
                    failed += 1
                
                # Save batch when full
                if len(current_batch) >= batch_size:
                    batch_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
                    torch.save(current_batch, batch_path)
                    batch_num += 1
                    current_batch = []
                    
                    # Save progress after each batch
                    save_progress(output_dir, processed_ids, failed)
                    
                pbar.set_postfix({
                    'done': successful,
                    'failed': failed,
                    'batch': batch_num
                })
                
            except Exception as e:
                failed += 1
    
    # Save remaining graphs
    if len(current_batch) > 0:
        batch_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
        torch.save(current_batch, batch_path)
        print(f"\nSaved final batch with {len(current_batch)} graphs")
    
    # Save final progress
    save_progress(output_dir, processed_ids, failed)
    
    # Summary
    print(f"\n{'='*50}")
    print(f"Conversion Complete!")
    print(f"{'='*50}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {output_dir}")
    
    # Save metadata
    metadata = {
        'total_graphs': successful,
        'failed': failed,
        'threshold': threshold,
        'batch_size': batch_size
    }
    torch.save(metadata, output_dir / 'metadata.pt')


def main():
    parser = argparse.ArgumentParser(description='Convert PDB files to PyTorch Geometric graphs')
    parser.add_argument('--pdb_dir', type=str, default='pdbs',
                        help='Directory containing PDB files')
    parser.add_argument('--output_dir', type=str, default='graphs',
                        help='Output directory for .pt files')
    parser.add_argument('--threshold', type=float, default=8.0,
                        help='Distance threshold in Angstroms (default: 8.0)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of parallel workers (default: 4)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Number of graphs per batch file (default: 100)')
    
    args = parser.parse_args()
    
    convert_pdb_folder(
        pdb_dir=args.pdb_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        num_workers=args.num_workers,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()
