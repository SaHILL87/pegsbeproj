"""
PDB to PyG Graph Converter - v9 (Rich Node + Edge Features)

Generates graphs with 40-dim node features and 5-dim edge features
for the v9 dual-conv GNN architecture.

Node features (40-dim):
  [0:20]  - One-hot amino acid encoding
  [20:28] - Physicochemical properties (hydropathy, volume, charge, polarity,
             aromatic, H-bond donors, H-bond acceptors, flexibility)
  [28:40] - Structural features (relative_position, sin/cos position,
             distance_to_center, local_density, centered_coords×3,
             curvature, normalized_positions×2, chain_length_normalized)

Edge features (5-dim):
  [0] normalized_distance   = dist / threshold
  [1] sequence_separation   = |i - j| / n
  [2] backbone_indicator    = 1.0 if |i - j| == 1
  [3] local_contact         = 1.0 if |i - j| <= 4
  [4] distance_decay        = exp(-dist / 5.0)

Compatible with dataset.py (batch file format) and model_v9.py.

Usage:
    python pdb_to_pyg_v9.py --pdb-dir pdbs --output-dir graphs_v9
    python pdb_to_pyg_v9.py --pdb-dir pdbs --output-dir graphs_v9 --resume
    python pdb_to_pyg_v9.py --pdb-dir pdbs --output-dir graphs_v9 --workers 8
"""

import os
import argparse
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

warnings.filterwarnings("ignore")

# =============================================================================
# Constants
# =============================================================================

V9_NODE_DIM = 40
V9_EDGE_DIM = 5

AMINO_ACIDS = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

# ---------------------------------------------------------------------------
# Physicochemical properties for each amino acid (8 features)
# Sources: Kyte-Doolittle hydropathy, residue molecular volume,
#          charge at pH 7, polarity index, aromaticity, H-bond donors/acceptors,
#          Vihinen flexibility index.
# ---------------------------------------------------------------------------
AA_PROPERTIES: Dict[str, List[float]] = {
    #                hydropathy, volume, charge, polarity, aromatic, hb_donors, hb_acceptors, flexibility
    'ALA': [ 1.8,   88.6,  0.0,  0.0,  0.0,  0.0,  0.0,  0.357],
    'ARG': [-4.5,  173.4,  1.0,  1.0,  0.0,  5.0,  1.0,  0.529],
    'ASN': [-3.5,  114.1,  0.0,  1.0,  0.0,  2.0,  2.0,  0.463],
    'ASP': [-3.5,  111.1, -1.0,  1.0,  0.0,  0.0,  3.0,  0.511],
    'CYS': [ 2.5,  108.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.346],
    'GLN': [-3.5,  143.8,  0.0,  1.0,  0.0,  2.0,  2.0,  0.493],
    'GLU': [-3.5,  138.4, -1.0,  1.0,  0.0,  0.0,  3.0,  0.497],
    'GLY': [-0.4,   60.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.544],
    'HIS': [-3.2,  153.2,  0.5,  1.0,  1.0,  1.0,  1.0,  0.323],
    'ILE': [ 4.5,  166.7,  0.0,  0.0,  0.0,  0.0,  0.0,  0.462],
    'LEU': [ 3.8,  166.7,  0.0,  0.0,  0.0,  0.0,  0.0,  0.365],
    'LYS': [-3.9,  168.6,  1.0,  1.0,  0.0,  3.0,  0.0,  0.466],
    'MET': [ 1.9,  162.9,  0.0,  0.0,  0.0,  0.0,  1.0,  0.295],
    'PHE': [ 2.8,  189.9,  0.0,  0.0,  1.0,  0.0,  0.0,  0.314],
    'PRO': [-1.6,  112.7,  0.0,  0.0,  0.0,  0.0,  0.0,  0.509],
    'SER': [-0.8,   89.0,  0.0,  1.0,  0.0,  1.0,  1.0,  0.507],
    'THR': [-0.7,  116.1,  0.0,  1.0,  0.0,  1.0,  1.0,  0.444],
    'TRP': [-0.9,  227.8,  0.0,  0.0,  1.0,  1.0,  0.0,  0.305],
    'TYR': [-1.3,  193.6,  0.0,  1.0,  1.0,  1.0,  1.0,  0.420],
    'VAL': [ 4.2,  140.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.386],
}

# Precompute normalization ranges for physicochemical features
_all_props = np.array(list(AA_PROPERTIES.values()), dtype=np.float32)  # (20, 8)
_PROP_MIN = _all_props.min(axis=0)
_PROP_MAX = _all_props.max(axis=0)
_PROP_RANGE = np.where((_PROP_MAX - _PROP_MIN) > 1e-8, _PROP_MAX - _PROP_MIN, 1.0)


# =============================================================================
# Resume utilities
# =============================================================================

def recover_processed_from_batches(output_dir: Path):
    """Scan existing batch files to recover which graphs were already processed."""
    processed_graph_ids = set()
    processed_pdb_ids = set()

    batch_files = sorted(output_dir.glob("graphs_batch_*.pt"))
    print(f"[RESUME] Found {len(batch_files)} existing batch files")

    for bf in batch_files:
        try:
            graphs = torch.load(bf, map_location="cpu", weights_only=False)
            for g in graphs:
                gid = g.graph_id
                processed_graph_ids.add(gid)
                processed_pdb_ids.add(gid.split("-")[0])
        except Exception as e:
            print(f"[WARN] Could not read {bf.name}: {e}")

    print(f"[RESUME] Recovered {len(processed_graph_ids)} graphs "
          f"from {len(processed_pdb_ids)} PDBs")
    return processed_graph_ids, processed_pdb_ids, len(batch_files)


# =============================================================================
# Node Feature Construction (40-dim)
# =============================================================================

def get_physicochemical_features(resname: str) -> np.ndarray:
    """Return normalized 8-dim physicochemical feature vector."""
    if len(resname) == 1:
        resname = ONE_TO_THREE.get(resname, 'ALA')
    resname = resname.upper()
    raw = np.array(AA_PROPERTIES.get(resname, AA_PROPERTIES['ALA']), dtype=np.float32)
    return (raw - _PROP_MIN) / _PROP_RANGE  # normalized to [0, 1]


def get_onehot_features(resname: str) -> np.ndarray:
    """Return 20-dim one-hot amino acid encoding."""
    onehot = np.zeros(20, dtype=np.float32)
    if len(resname) == 1:
        resname = ONE_TO_THREE.get(resname, 'ALA')
    idx = AA_TO_IDX.get(resname.upper(), 0)
    onehot[idx] = 1.0
    return onehot


def compute_structural_features(coords: np.ndarray) -> np.ndarray:
    """
    Compute 12-dim structural features for each residue from CA coordinates.

    Features:
      [0]    relative_position   = i / (n - 1)
      [1]    sin_position         = sin(2π * i / n)
      [2]    cos_position         = cos(2π * i / n)
      [3]    distance_to_center   = ||coord_i - centroid|| / max_dist  (normalized)
      [4]    local_density        = # neighbors within 10Å / max_possible  (normalized)
      [5:8]  centered_coords      = (coord_i - centroid) / max_dist  (3-dim)
      [8]    curvature            = angle between consecutive CA-CA vectors (normalized)
      [9:11] normalized_positions = coord_i / max_abs  (x/max, y/max, z/max)  (2-dim?)

    Actually we'll use 12 clean features:
      [0]  relative_position
      [1]  sin_position
      [2]  cos_position
      [3]  distance_to_center (normalized)
      [4]  local_density (normalized)
      [5]  centered_x
      [6]  centered_y
      [7]  centered_z
      [8]  curvature (normalized)
      [9]  norm_x
      [10] norm_y
      [11] chain_length_normalized = n / 5000

    Args:
        coords: (N, 3) array of CA coordinates

    Returns:
        structural: (N, 12) array of structural features
    """
    n = len(coords)
    structural = np.zeros((n, 12), dtype=np.float32)

    if n == 0:
        return structural

    # --- Positional encoding ---
    for i in range(n):
        structural[i, 0] = i / max(n - 1, 1)  # relative position
        structural[i, 1] = np.sin(2.0 * np.pi * i / max(n, 1))  # sin position
        structural[i, 2] = np.cos(2.0 * np.pi * i / max(n, 1))  # cos position

    # --- Distance to centroid ---
    centroid = coords.mean(axis=0)
    dists_to_center = np.linalg.norm(coords - centroid, axis=1)
    max_dist = dists_to_center.max() + 1e-8
    structural[:, 3] = dists_to_center / max_dist

    # --- Local density (neighbors within 10Å) ---
    tree = cKDTree(coords)
    for i in range(n):
        count = len(tree.query_ball_point(coords[i], r=10.0)) - 1  # exclude self
        structural[i, 4] = count / max(n - 1, 1)

    # --- Centered coordinates ---
    centered = (coords - centroid) / max_dist
    structural[:, 5] = centered[:, 0]
    structural[:, 6] = centered[:, 1]
    structural[:, 7] = centered[:, 2]

    # --- Curvature (angle between consecutive CA-CA vectors) ---
    for i in range(1, n - 1):
        v1 = coords[i] - coords[i - 1]
        v2 = coords[i + 1] - coords[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 > 1e-8 and n2 > 1e-8:
            cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            structural[i, 8] = np.arccos(cos_angle) / np.pi  # [0, 1]
        else:
            structural[i, 8] = 0.5
    if n > 2:
        structural[0, 8] = structural[1, 8]
        structural[n - 1, 8] = structural[n - 2, 8]

    # --- Normalized coordinates (x/max_abs, y/max_abs) ---
    max_abs = np.abs(coords).max() + 1e-8
    norm_coords = coords / max_abs
    structural[:, 9] = norm_coords[:, 0]
    structural[:, 10] = norm_coords[:, 1]

    # --- Chain length normalized ---
    structural[:, 11] = n / 5000.0

    return structural


def build_node_features(residue_names: List[str], coords: np.ndarray) -> np.ndarray:
    """
    Build complete 40-dim node feature matrix.

    Args:
        residue_names: list of 3-letter amino acid codes
        coords: (N, 3) CA coordinates

    Returns:
        features: (N, 40) float32 array
    """
    n = len(residue_names)
    features = np.zeros((n, V9_NODE_DIM), dtype=np.float32)

    # One-hot (20)
    for i, name in enumerate(residue_names):
        features[i, :20] = get_onehot_features(name)

    # Physicochemical (8)
    for i, name in enumerate(residue_names):
        features[i, 20:28] = get_physicochemical_features(name)

    # Structural (12)
    structural = compute_structural_features(coords)
    features[:, 28:40] = structural

    return features


# =============================================================================
# Edge Feature Construction (5-dim)
# =============================================================================

def build_edges(coords: np.ndarray, seq_indices: np.ndarray,
                threshold: float, max_neighbors: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build edges with 5-dim features.

    Args:
        coords: (N, 3) CA coordinates
        seq_indices: (N,) original sequence indices for each residue
        threshold: distance cutoff in Angstroms
        max_neighbors: max edges per node

    Returns:
        edge_index: (2, E) int64
        edge_attr: (E, 5) float32
    """
    n = len(coords)
    tree = cKDTree(coords)

    src, dst = [], []
    for i in range(n):
        neighbors = [j for j in tree.query_ball_point(coords[i], r=threshold) if j != i]
        if len(neighbors) > max_neighbors:
            neighbors = sorted(neighbors,
                               key=lambda j: np.linalg.norm(coords[i] - coords[j]))[:max_neighbors]
        for j in neighbors:
            src.append(i)
            dst.append(j)

    num_edges = len(src)
    if num_edges == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, V9_EDGE_DIM), dtype=np.float32)

    src = np.array(src, dtype=np.int64)
    dst = np.array(dst, dtype=np.int64)
    edge_index = np.stack([src, dst], axis=0)

    # Compute distances
    dists = np.linalg.norm(coords[src] - coords[dst], axis=1)

    # Sequence separations
    seq_sep = np.abs(seq_indices[src] - seq_indices[dst]).astype(np.float32)

    edge_attr = np.zeros((num_edges, V9_EDGE_DIM), dtype=np.float32)
    edge_attr[:, 0] = dists / threshold                          # normalized distance
    edge_attr[:, 1] = seq_sep / max(n, 1)                       # sequence separation
    edge_attr[:, 2] = (seq_sep == 1).astype(np.float32)         # backbone indicator
    edge_attr[:, 3] = (seq_sep <= 4).astype(np.float32)         # local contact
    edge_attr[:, 4] = np.exp(-dists / 5.0)                      # distance decay

    return edge_index, edge_attr


# =============================================================================
# PDB Processing
# =============================================================================

def extract_ca_coord(residue):
    """Extract CA atom coordinate from a residue."""
    if 'CA' in residue:
        return residue['CA'].get_coord()
    return None


def process_chain(chain, pdb_id: str, chain_id: str, args) -> Optional[Data]:
    """Process a single chain into a PyG Data object with v9 features."""
    coords_list = []
    resnames = []
    seq_indices = []
    seq_idx = 0

    for res in chain:
        if not is_aa(res, standard=True):
            continue
        ca = extract_ca_coord(res)
        if ca is None:
            continue
        coords_list.append(ca)
        resnames.append(res.get_resname())
        seq_indices.append(seq_idx)
        seq_idx += 1

    n = len(coords_list)
    if not (args.min_nodes <= n <= args.max_nodes):
        return None

    coords = np.asarray(coords_list, dtype=np.float32)
    seq_idx_arr = np.array(seq_indices, dtype=np.int64)

    # Build 40-dim node features
    node_feats = build_node_features(resnames, coords)

    # Build 5-dim edge features
    edge_index, edge_attr = build_edges(
        coords, seq_idx_arr, args.threshold, args.max_neighbors
    )

    if edge_index.shape[1] == 0:
        return None

    return Data(
        x=torch.from_numpy(node_feats),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        pos=torch.from_numpy(coords),
        graph_id=f"{pdb_id}-{chain_id}",
        pdb_id=pdb_id,
        chain_id=chain_id,
        num_nodes=n
    )


def process_pdb(pdb_path: str, args) -> List[Data]:
    """Process a PDB/CIF file into a list of PyG Data objects (one per chain)."""
    results = []
    pdb_id = Path(pdb_path).stem.upper()

    try:
        if pdb_path.endswith(".cif"):
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_id, pdb_path)
    except Exception as e:
        return results

    for model in structure:
        for chain in model:
            data = process_chain(chain, pdb_id, chain.id or "A", args)
            if data is not None:
                results.append(data)
        break  # first model only

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build v9 protein graphs (40-dim nodes, 5-dim edges)")
    parser.add_argument("--pdb-dir", required=True,
                        help="Directory containing PDB/CIF files")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to save graph batch files")
    parser.add_argument("--threshold", type=float, default=10.0,
                        help="Distance cutoff for edges in Angstroms (default: 10.0)")
    parser.add_argument("--max-neighbors", type=int, default=20,
                        help="Maximum neighbors per node (default: 20)")
    parser.add_argument("--min-nodes", type=int, default=10,
                        help="Minimum residues per chain (default: 10)")
    parser.add_argument("--max-nodes", type=int, default=5000,
                        help="Maximum residues per chain (default: 5000)")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Graphs per batch file (default: 100)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel workers (default: 4)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing batch files")
    args = parser.parse_args()

    pdb_dir = Path(args.pdb_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect PDB files
    pdb_files = sorted(
        list(pdb_dir.glob("*.pdb")) + list(pdb_dir.glob("*.cif"))
    )
    print(f"[INFO] Found {len(pdb_files)} PDB/CIF files in {pdb_dir}")

    # Resume support
    processed_graphs, processed_pdbs, batch_num = set(), set(), 0
    if args.resume:
        processed_graphs, processed_pdbs, batch_num = recover_processed_from_batches(output_dir)

    remaining = [p for p in pdb_files if p.stem.upper() not in processed_pdbs]
    print(f"[INFO] Processing {len(remaining)} remaining PDBs "
          f"(skipped {len(pdb_files) - len(remaining)} already done)")

    all_graphs = []
    total_graphs = len(processed_graphs)
    failed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_pdb, str(p), args): p for p in remaining}

        with tqdm(total=len(futures), desc="Processing PDBs") as pbar:
            for fut in as_completed(futures):
                try:
                    graphs = fut.result()
                    for g in graphs:
                        if g.graph_id in processed_graphs:
                            continue
                        all_graphs.append(g)
                        processed_graphs.add(g.graph_id)
                        total_graphs += 1

                        # Save batch when full
                        if len(all_graphs) >= args.batch_size:
                            out_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
                            torch.save(all_graphs, out_path)
                            batch_num += 1
                            all_graphs = []
                except Exception:
                    failed += 1
                pbar.update(1)

    # Save remaining graphs
    if all_graphs:
        out_path = output_dir / f"graphs_batch_{batch_num:04d}.pt"
        torch.save(all_graphs, out_path)
        batch_num += 1

    print(f"\n{'='*60}")
    print(f"  v9 Graph Construction Complete")
    print(f"{'='*60}")
    print(f"  Total graphs: {total_graphs}")
    print(f"  Batch files:  {batch_num}")
    print(f"  Failed PDBs:  {failed}")
    print(f"  Output dir:   {output_dir}")
    print(f"  Node dim:     {V9_NODE_DIM}")
    print(f"  Edge dim:     {V9_EDGE_DIM}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
