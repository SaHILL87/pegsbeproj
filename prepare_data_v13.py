"""
prepare_data_v13.py — Convert PDB + ESM2 embeddings to GOBoost DGL format

Creates the directory structure GOBoost expects:
  ../MyProjectData/DME{task}/DMEtrain/0.bin, 1.bin, ... + labels_{task}.pkl
  ../MyProjectData/DME{task}/DMEval/0.bin, 1.bin, ...   + labels_{task}.pkl
  ../MyProjectData/DME{task}/DMEtest/0.bin, 1.bin, ...  + labels_{task}.pkl

Usage:
  python prepare_data_v13.py --pdb-dir pdbs --esm2-dir output_v12/esm2_embeddings
  python prepare_data_v13.py --pdb-dir pdbs --esm2-dir output_v12/esm2_embeddings --task bp
"""

import os
import sys
import csv
import pickle
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import dgl
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


# Amino acid mapping (same as GOBoost)
RES3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}
AA_LIST = list("ARNDCQEGHILKMFPSTWYVX")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}


def aa_to_idx(seq):
    """Convert amino acid sequence to integer indices."""
    return torch.tensor([AA_TO_IDX.get(aa, 20) for aa in seq], dtype=torch.long)


def parse_pdb(pdb_file, contact_thresh=8.0):
    """
    Parse PDB file to extract:
      - C-alpha coordinates
      - Amino acid sequence
      - Contact edges (C-alpha distance < threshold)
    
    Returns:
        sequence: str
        edge_src: list of int
        edge_dst: list of int
        ca_coords: numpy array [N, 3]
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", str(pdb_file))
    
    ca_coords = []
    sequence = []
    
    for model in structure:
        for chain in model:
            for residue in chain:
                if not is_aa(residue, standard=True):
                    continue
                if 'CA' not in residue:
                    continue
                resname = residue.get_resname()
                aa = RES3TO1.get(resname, 'X')
                if aa != 'X':
                    ca_coords.append(residue['CA'].get_coord())
                    sequence.append(aa)
        break  # first model only
    
    if len(ca_coords) < 5:
        return None, None, None, None
    
    ca_coords = np.array(ca_coords)
    seq_str = ''.join(sequence)
    
    # Compute contact map
    N = len(ca_coords)
    edge_src, edge_dst = [], []
    for i in range(N):
        for j in range(i + 1, N):
            dist = np.linalg.norm(ca_coords[i] - ca_coords[j])
            if dist < contact_thresh:
                edge_src.extend([i, j])
                edge_dst.extend([j, i])
    
    # Add self-loops
    edge_src.extend(range(N))
    edge_dst.extend(range(N))
    
    return seq_str, edge_src, edge_dst, ca_coords


def load_esm2_embedding(esm2_dir, pdb_id):
    """Load pre-computed ESM2 embedding for a PDB."""
    pt_path = os.path.join(esm2_dir, f"{pdb_id}.pt")
    if not os.path.exists(pt_path):
        # Try uppercase
        pt_path = os.path.join(esm2_dir, f"{pdb_id.upper()}.pt")
    if not os.path.exists(pt_path):
        return None
    
    data = torch.load(pt_path, map_location='cpu', weights_only=False)
    if isinstance(data, dict):
        if 'esm_emb' in data:
            emb = data['esm_emb'].float()
        elif 'embedding' in data:
            emb = data['embedding'].float()
        else:
            return None
    elif isinstance(data, torch.Tensor):
        emb = data.float()
    else:
        return None
    
    return emb


def create_dgl_graph(sequence, edge_src, edge_dst, esm_emb=None, esm_dim=1280):
    """
    Create a DGL graph matching GOBoost format.
    
    Args:
        sequence: amino acid string
        edge_src, edge_dst: edges
        esm_emb: [N, D] ESM2 embedding (optional)
        esm_dim: ESM2 embedding dimension
    """
    N = len(sequence)
    
    g = dgl.graph((edge_src, edge_dst), num_nodes=N)
    
    # Native amino acid indices (for one-hot embedding in MEGraph)
    native_x = aa_to_idx(sequence)
    g.ndata['native_x'] = native_x
    
    # ESM2 features
    if esm_emb is not None:
        # Match number of nodes (ESM2 might have different length)
        if esm_emb.shape[0] >= N:
            feat = esm_emb[:N]
        else:
            # Pad with zeros
            feat = torch.zeros(N, esm_emb.shape[1])
            feat[:esm_emb.shape[0]] = esm_emb
        
        # Ensure correct dim
        if feat.shape[1] != esm_dim:
            # Pad or truncate
            new_feat = torch.zeros(N, esm_dim)
            d = min(feat.shape[1], esm_dim)
            new_feat[:, :d] = feat[:, :d]
            feat = new_feat
        
        g.ndata['feat'] = feat.float()
    else:
        # Placeholder: random features (model will still learn from structure)
        g.ndata['feat'] = torch.randn(N, esm_dim) * 0.01
    
    return g


def load_annotations(annot_file):
    """Load GO annotations (same as GOBoost)."""
    onts = ['mf', 'bp', 'cc']
    prot2annot = {}
    goterms = {ont: [] for ont in onts}
    gonames = {ont: [] for ont in onts}
    
    with open(annot_file, mode='r') as tsvfile:
        reader = csv.reader(tsvfile, delimiter='\t')
        next(reader, None)
        goterms[onts[0]] = next(reader)
        next(reader, None)
        gonames[onts[0]] = next(reader)
        next(reader, None)
        goterms[onts[1]] = next(reader)
        next(reader, None)
        gonames[onts[1]] = next(reader)
        next(reader, None)
        goterms[onts[2]] = next(reader)
        next(reader, None)
        gonames[onts[2]] = next(reader)
        next(reader, None)
        counts = {ont: np.zeros(len(goterms[ont]), dtype=float) for ont in onts}
        for row in reader:
            prot, prot_goterms = row[0], row[1:]
            prot2annot[prot] = {ont: [] for ont in onts}
            for i in range(3):
                goterm_indices = [goterms[onts[i]].index(goterm)
                                  for goterm in prot_goterms[i].split(',') if goterm != '']
                prot2annot[prot][onts[i]] = np.zeros(len(goterms[onts[i]]))
                prot2annot[prot][onts[i]][goterm_indices] = 1.0
                counts[onts[i]][goterm_indices] += 1.0
    
    return prot2annot, goterms, gonames, counts


def load_split(split_file):
    """Load split file (one chain ID per line)."""
    with open(split_file) as f:
        return [line.strip() for line in f if line.strip()]


def get_head_tail_split(counts, task, head_sizes={'bp': 300, 'cc': 50, 'mf': 100}):
    """
    Split GO terms into head (frequent) and tail (rare), matching GOBoost.
    Returns indices for head and tail terms.
    """
    sorted_indices = np.argsort(-counts)
    n_head = head_sizes.get(task, 100)
    head_indices = np.sort(sorted_indices[:n_head])
    tail_indices = np.sort(sorted_indices[n_head:])
    return head_indices, tail_indices


def process_split(
    split_ids, pdb_dir, esm2_dir, prot2annot, goterms, task,
    output_dir, esm_dim=1280, contact_thresh=8.0,
):
    """
    Process one split (train/val/test) into DGL .bin files + label pickle.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    n_terms = len(goterms[task])
    labels_list = []
    processed = 0
    skipped = 0
    
    for idx, chain_id in enumerate(tqdm(split_ids, desc=f"  {os.path.basename(output_dir)}")):
        # Get PDB ID (strip chain suffix)
        pdb_id = chain_id.split('-')[0] if '-' in chain_id else chain_id
        
        # Find PDB file
        pdb_file = None
        for ext in ['.pdb', '.cif']:
            candidate = os.path.join(pdb_dir, f"{pdb_id}{ext}")
            if os.path.exists(candidate):
                pdb_file = candidate
                break
            candidate = os.path.join(pdb_dir, f"{pdb_id.lower()}{ext}")
            if os.path.exists(candidate):
                pdb_file = candidate
                break
            candidate = os.path.join(pdb_dir, f"{pdb_id.upper()}{ext}")
            if os.path.exists(candidate):
                pdb_file = candidate
                break
        
        if pdb_file is None:
            skipped += 1
            continue
        
        # Parse PDB
        try:
            seq, edge_src, edge_dst, _ = parse_pdb(pdb_file, contact_thresh)
        except Exception:
            skipped += 1
            continue
        
        if seq is None:
            skipped += 1
            continue
        
        # Load ESM2 embedding
        esm_emb = None
        if esm2_dir:
            esm_emb = load_esm2_embedding(esm2_dir, pdb_id)
        
        # Create DGL graph
        try:
            g = create_dgl_graph(seq, edge_src, edge_dst, esm_emb, esm_dim)
        except Exception:
            skipped += 1
            continue
        
        # Save graph
        bin_path = os.path.join(output_dir, f"{processed}.bin")
        dgl.save_graphs(bin_path, [g])
        
        # Get label
        # Try chain ID first, then PDB ID
        if chain_id in prot2annot:
            label = prot2annot[chain_id][task]
        elif pdb_id in prot2annot:
            label = prot2annot[pdb_id][task]
        else:
            label = np.zeros(n_terms)
        
        labels_list.append(torch.from_numpy(label).float())
        processed += 1
    
    # Save labels as pickle (GOBoost format)
    if labels_list:
        labels_tensor = torch.stack(labels_list)
        
        # Save All labels
        with open(os.path.join(output_dir, f"labels_{task}.pkl"), 'wb') as f:
            pickle.dump(labels_tensor, f)
        
        # Compute head/tail splits for labels
        counts = labels_tensor.sum(dim=0).numpy()
        head_indices, tail_indices = get_head_tail_split(
            counts, task
        )
        
        # Head labels
        head_labels = labels_tensor[:, head_indices]
        with open(os.path.join(output_dir, f"labels_Head_{task}.pkl"), 'wb') as f:
            pickle.dump(head_labels, f)
        
        # Tail labels
        tail_labels = labels_tensor[:, tail_indices]
        with open(os.path.join(output_dir, f"labels_Long_Tail_{task}.pkl"), 'wb') as f:
            pickle.dump(tail_labels, f)
    
    print(f"  → Processed: {processed}, Skipped: {skipped}")
    return processed


def create_distribution_file(labels_tensor, output_path):
    """Create distribution file (comma-separated counts per term)."""
    counts = labels_tensor.sum(dim=0).int().tolist()
    with open(output_path, 'w') as f:
        f.write(', '.join(map(str, counts)))
    print(f"  → Saved distribution: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare DGL data for GOBoost v13")
    parser.add_argument("--pdb-dir", type=str, default="pdbs",
                        help="Directory with PDB files")
    parser.add_argument("--esm2-dir", type=str, default="output_v12/esm2_embeddings",
                        help="Directory with ESM2 .pt embeddings")
    parser.add_argument("--annot-file", type=str,
                        default="nrPDB-GO_2019.06.18_annot.tsv")
    parser.add_argument("--train-split", type=str,
                        default="nrPDB-GO_2019.06.18_train.txt")
    parser.add_argument("--valid-split", type=str,
                        default="nrPDB-GO_2019.06.18_valid.txt")
    parser.add_argument("--test-split", type=str,
                        default="nrPDB-GO_2019.06.18_test.txt")
    parser.add_argument("--output-base", type=str, default="../MyProjectData",
                        help="Base output directory")
    parser.add_argument("--task", type=str, default="all",
                        choices=["mf", "bp", "cc", "all"],
                        help="Which ontology to prepare (default: all)")
    parser.add_argument("--contact-thresh", type=float, default=8.0,
                        help="C-alpha contact distance threshold (Angstrom)")
    parser.add_argument("--esm-dim", type=int, default=1280,
                        help="ESM2 embedding dimension")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Data Preparation for GOBoost v13")
    print("=" * 60)
    
    # Load annotations
    print("\n[1/4] Loading annotations...")
    prot2annot, goterms, gonames, counts = load_annotations(args.annot_file)
    print(f"  Proteins: {len(prot2annot)}")
    for ont in ['mf', 'bp', 'cc']:
        print(f"  {ont.upper()} terms: {len(goterms[ont])}")
    
    # Load splits
    print("\n[2/4] Loading splits...")
    train_ids = load_split(args.train_split)
    valid_ids = load_split(args.valid_split)
    test_ids = load_split(args.test_split)
    print(f"  Train: {len(train_ids)}, Val: {len(valid_ids)}, Test: {len(test_ids)}")
    
    # Determine tasks
    tasks = ['mf', 'bp', 'cc'] if args.task == 'all' else [args.task]
    
    # Process each task
    print(f"\n[3/4] Processing tasks: {', '.join(t.upper() for t in tasks)}")
    
    for task in tasks:
        print(f"\n{'─'*40}")
        print(f"  Processing {task.upper()} ({len(goterms[task])} terms)")
        print(f"{'─'*40}")
        
        base_dir = os.path.join(args.output_base, f"DME{task}")
        
        # Process each split
        for split_name, split_ids in [
            ('train', train_ids),
            ('val', valid_ids),
            ('test', test_ids),
        ]:
            out_dir = os.path.join(base_dir, f"DME{split_name}")
            print(f"\n  [{task.upper()}] {split_name} → {out_dir}")
            
            n = process_split(
                split_ids=split_ids,
                pdb_dir=args.pdb_dir,
                esm2_dir=args.esm2_dir,
                prot2annot=prot2annot,
                goterms=goterms,
                task=task,
                output_dir=out_dir,
                esm_dim=args.esm_dim,
                contact_thresh=args.contact_thresh,
            )
    
    # Create distribution files (if not already present)
    print(f"\n[4/4] Checking distribution files...")
    dist_dir = os.path.join("GOBoost", "data", "DMETrain")
    os.makedirs(dist_dir, exist_ok=True)
    
    for task in tasks:
        dist_path = os.path.join(dist_dir, f"distribution_{task}.txt")
        if not os.path.exists(dist_path):
            # Load train labels to compute
            train_label_path = os.path.join(
                args.output_base, f"DME{task}", "DMEtrain", f"labels_{task}.pkl"
            )
            if os.path.exists(train_label_path):
                with open(train_label_path, 'rb') as f:
                    labels = pickle.load(f)
                create_distribution_file(labels, dist_path)
        else:
            print(f"  Distribution file exists: {dist_path}")
    
    print(f"\n{'='*60}")
    print("  Data preparation COMPLETE!")
    print(f"{'='*60}")
    print(f"\n  Output: {os.path.abspath(args.output_base)}")
    print(f"\n  Next: run training with:")
    print(f"  python run_pipeline_v13.py --sub_function bp --epochs 200 --batch_size 32 \\")
    print(f"    --config-file ./GOBoost/configs/best/cfg_protein_bp.py")


if __name__ == "__main__":
    main()
