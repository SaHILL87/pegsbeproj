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

warnings.filterwarnings("ignore")

# =============================================================================
# Constants
# =============================================================================

AMINO_ACIDS = [
    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

ONE_TO_THREE = {
    'A':'ALA','R':'ARG','N':'ASN','D':'ASP','C':'CYS','Q':'GLN',
    'E':'GLU','G':'GLY','H':'HIS','I':'ILE','L':'LEU','K':'LYS',
    'M':'MET','F':'PHE','P':'PRO','S':'SER','T':'THR','W':'TRP',
    'Y':'TYR','V':'VAL'
}

V7_EDGE_DIM = 6

# =============================================================================
# Resume utilities (CRITICAL)
# =============================================================================

def recover_processed_from_batches(output_dir: Path):
    processed_graph_ids = set()
    processed_pdb_ids = set()

    batch_files = sorted(output_dir.glob("graphs_batch_*.pt"))
    print(f"[RESUME] Found {len(batch_files)} existing batch files")

    for bf in batch_files:
        try:
            graphs = torch.load(bf, map_location="cpu")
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
# Feature helpers
# =============================================================================

def get_residue_features(residue_name: str) -> np.ndarray:
    onehot = np.zeros(20, dtype=np.float32)
    if len(residue_name) == 1:
        residue_name = ONE_TO_THREE.get(residue_name, 'ALA')
    idx = AA_TO_IDX.get(residue_name.upper(), 0)
    onehot[idx] = 1.0
    return onehot

def extract_ca_coord(residue):
    if 'CA' in residue:
        return residue['CA'].get_coord()
    return None

# =============================================================================
# Geometry
# =============================================================================

def compute_direction_vector(pi, pj):
    d = pj - pi
    n = np.linalg.norm(d)
    return (d / n).astype(np.float32) if n > 1e-8 else np.zeros(3, dtype=np.float32)

def compute_edge_angle(d1, d2):
    return np.arccos(np.clip(np.dot(d1, d2), -1.0, 1.0))

def compute_local_angle_statistics(i, neighbors, coords):
    if len(neighbors) < 2:
        return 0.5, 0.0

    dirs = []
    for j in neighbors:
        v = compute_direction_vector(coords[i], coords[j])
        if np.linalg.norm(v) > 0:
            dirs.append(v)

    if len(dirs) < 2:
        return 0.5, 0.0

    angles = []
    for a in range(len(dirs)):
        for b in range(a + 1, len(dirs)):
            angles.append(compute_edge_angle(dirs[a], dirs[b]))

    if not angles:
        return 0.5, 0.0

    return float(np.mean(angles) / np.pi), float(np.std(angles) / np.pi)

def build_edges(coords, cutoff, max_neighbors, include_angles):
    tree = cKDTree(coords)
    edges_src, edges_dst, dists, dirs = [], [], [], []
    neighbors_map = {}

    for i in range(len(coords)):
        neigh = [j for j in tree.query_ball_point(coords[i], r=cutoff) if j != i]
        if len(neigh) > max_neighbors:
            neigh = sorted(neigh, key=lambda j: np.linalg.norm(coords[i] - coords[j]))[:max_neighbors]
        neighbors_map[i] = neigh
        for j in neigh:
            edges_src.append(i)
            edges_dst.append(j)
            dists.append(np.linalg.norm(coords[i] - coords[j]))
            dirs.append(compute_direction_vector(coords[i], coords[j]))

    angle_mean, angle_std = [], []
    for i in edges_src:
        if include_angles:
            m, s = compute_local_angle_statistics(i, neighbors_map[i], coords)
        else:
            m, s = 0.5, 0.0
        angle_mean.append(m)
        angle_std.append(s)

    edge_attr = np.zeros((len(edges_src), V7_EDGE_DIM), dtype=np.float32)
    edge_attr[:, 0] = dists
    edge_attr[:, 1:4] = np.array(dirs)
    edge_attr[:, 4] = angle_mean
    edge_attr[:, 5] = angle_std

    return (
        np.array([edges_src, edges_dst], dtype=np.int64),
        edge_attr
    )

# =============================================================================
# Chain + PDB processing
# =============================================================================

def process_chain(chain, pdb_id, chain_id, args):
    coords, feats = [], []

    for res in chain:
        if not is_aa(res, standard=True):
            continue
        ca = extract_ca_coord(res)
        if ca is None:
            continue
        coords.append(ca)
        feats.append(get_residue_features(res.get_resname()))

    if not (args.min_nodes <= len(coords) <= args.max_nodes):
        return None

    coords = np.asarray(coords, dtype=np.float32)
    feats = np.asarray(feats, dtype=np.float32)

    edge_index, edge_attr = build_edges(
        coords, args.threshold, args.max_neighbors, not args.no_angles
    )

    if edge_index.shape[1] == 0:
        return None

    return Data(
        x=torch.from_numpy(feats),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        pos=torch.from_numpy(coords),
        graph_id=f"{pdb_id}-{chain_id}",
        pdb_id=pdb_id,
        chain_id=chain_id,
        num_nodes=len(coords)
    )

def process_pdb(pdb_path, args):
    results = []
    pdb_id = Path(pdb_path).stem.upper()
    parser = MMCIFParser(QUIET=True) if pdb_path.endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_path)

    for model in structure:
        for chain in model:
            data = process_chain(chain, pdb_id, chain.id or "A", args)
            if data:
                results.append(data)
        break
    return results

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float, default=8.0)
    parser.add_argument("--max-neighbors", type=int, default=20)
    parser.add_argument("--min-nodes", type=int, default=10)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-angles", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    pdb_files = list(Path(args.pdb_dir).glob("*.pdb")) + list(Path(args.pdb_dir).glob("*.cif"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_graphs, processed_pdbs, batch_num = set(), set(), 0

    if args.resume:
        processed_graphs, processed_pdbs, batch_num = recover_processed_from_batches(output_dir)

    pdb_files = [p for p in pdb_files if p.stem.upper() not in processed_pdbs]
    print(f"[INFO] Submitting {len(pdb_files)} remaining PDBs")

    all_graphs = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_pdb, str(p), args): p for p in pdb_files}
        for fut in tqdm(as_completed(futures), total=len(futures)):
            try:
                graphs = fut.result()
                for g in graphs:
                    if g.graph_id in processed_graphs:
                        continue
                    all_graphs.append(g)
                    processed_graphs.add(g.graph_id)

                    if len(all_graphs) >= args.batch_size:
                        torch.save(all_graphs, output_dir / f"graphs_batch_{batch_num:04d}.pt")
                        batch_num += 1
                        all_graphs = []
            except Exception:
                pass

    if all_graphs:
        torch.save(all_graphs, output_dir / f"graphs_batch_{batch_num:04d}.pt")

    print("DONE")

if __name__ == "__main__":
    main()
