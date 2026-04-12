"""
Preprocessing for v15: IC weights, Lin similarity matrices, broad CC ancestors,
cross-ontology coupling rules.

Run ONCE before training v15. Saves all artifacts to output_v15/preprocessing/.

Usage:
    python preprocess_v15.py
    python preprocess_v15.py --output-dir output_v15/preprocessing --obo-file go-basic.obo
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from tqdm import tqdm


# ════════════════════════════════════════════════════════════════
#  Annotation loader (minimal, does not depend on dataset_v11)
# ════════════════════════════════════════════════════════════════

def load_annotations(annot_file: str) -> Tuple[Dict, List, List, List]:
    """
    Parse nrPDB-GO annotation TSV with structured ### header sections.
    Returns (annotations, mf_terms, bp_terms, cc_terms).
    annotations = {pdb_chain: {'mf': [...], 'bp': [...], 'cc': [...]}}

    The vocabulary (mf/bp/cc_terms) is taken from the ### header sections
    to stay consistent with dataset_v11.py's ProteinAnnotationParser.
    """
    annotations: Dict[str, Dict[str, List[str]]] = {}
    mf_vocab: List[str] = []
    bp_vocab: List[str] = []
    cc_vocab: List[str] = []

    with open(annot_file, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Parse vocabulary from ### GO-terms headers
        if line.startswith('### GO-terms (molecular_function)'):
            i += 1
            if i < len(lines):
                mf_vocab = [t for t in lines[i].strip().split('\t') if t.startswith('GO:')]
            i += 1
            continue

        if line.startswith('### GO-terms (biological_process)'):
            i += 1
            if i < len(lines):
                bp_vocab = [t for t in lines[i].strip().split('\t') if t.startswith('GO:')]
            i += 1
            continue

        if line.startswith('### GO-terms (cellular_component)'):
            i += 1
            if i < len(lines):
                cc_vocab = [t for t in lines[i].strip().split('\t') if t.startswith('GO:')]
            i += 1
            continue

        # Skip other header lines (### GO-names, blank lines)
        if line.startswith('###') or not line:
            i += 1
            continue

        # Data row: PDB-CHAIN  MF_TERMS  BP_TERMS  CC_TERMS
        parts = line.split('\t')
        if len(parts) >= 4 and len(parts[0]) >= 4:
            pdb_chain = parts[0].strip()
            mf_terms = [t for t in parts[1].split(',') if t.startswith('GO:')]
            bp_terms = [t for t in parts[2].split(',') if t.startswith('GO:')]
            cc_terms = [t for t in parts[3].split(',') if t.startswith('GO:')]
            annotations[pdb_chain] = {'mf': mf_terms, 'bp': bp_terms, 'cc': cc_terms}

        i += 1

    print(f"[Annot] Loaded {len(annotations)} proteins | MF:{len(mf_vocab)} BP:{len(bp_vocab)} CC:{len(cc_vocab)}")
    return annotations, mf_vocab, bp_vocab, cc_vocab


def load_split_ids(split_file: str) -> Set[str]:
    """Load PDB chain IDs from a split file (one per line)."""
    ids = set()
    if not Path(split_file).exists():
        return ids
    with open(split_file) as f:
        for line in f:
            ids.add(line.strip())
    return ids


# ════════════════════════════════════════════════════════════════
#  Information Content
# ════════════════════════════════════════════════════════════════

def compute_ic_weights(
    annotations: Dict,
    go_terms: List[str],
    go_hierarchy,
    split_ids: Set[str] = None,
) -> np.ndarray:
    """
    Compute normalized IC weights for each GO term in the vocabulary.

    IC(t) = -log( freq(t) ) where freq(t) = count(proteins annotated with t or
    any descendant) / total_proteins.

    Uses training split only to avoid test leakage.

    Returns:
        ic_weights: [C] float32, normalized to [0,1]
    """
    term_to_idx = {t: i for i, t in enumerate(go_terms)}
    term_set = set(go_terms)
    counts = np.zeros(len(go_terms), dtype=np.float64)

    pid_list = list(annotations.keys())
    if split_ids:
        pid_list = [p for p in pid_list if p in split_ids]

    N = len(pid_list)
    if N == 0:
        print("[IC] Warning: no proteins in split; using all")
        pid_list = list(annotations.keys())
        N = len(pid_list)

    # Determine which ontology key this vocabulary belongs to
    sample_term = go_terms[0]
    ns = go_hierarchy.term_namespace.get(sample_term, '')
    if 'molecular' in ns:
        ont_key = 'mf'
    elif 'biological' in ns:
        ont_key = 'bp'
    else:
        ont_key = 'cc'

    for pid in tqdm(pid_list, desc=f"  IC [{ont_key}]"):
        raw_terms = annotations[pid].get(ont_key, [])
        # Propagate annotations to ancestors (true-path rule)
        expanded = set(raw_terms)
        for t in raw_terms:
            expanded |= go_hierarchy.get_ancestors(t)
        for t in expanded:
            if t in term_to_idx:
                counts[term_to_idx[t]] += 1

    freq = counts / max(N, 1)
    freq = np.clip(freq, 1e-10, 1.0)
    ic = -np.log(freq)
    ic_max = ic.max()
    if ic_max > 0:
        ic_normalized = (ic / ic_max).astype(np.float32)
    else:
        ic_normalized = np.ones(len(go_terms), dtype=np.float32)

    print(f"  IC [{ont_key}]: min={ic_normalized.min():.3f} max={ic_normalized.max():.3f} "
          f"mean={ic_normalized.mean():.3f}")
    return ic_normalized, ic  # also return raw IC for Lin sim


# ════════════════════════════════════════════════════════════════
#  Lin Similarity Matrix
# ════════════════════════════════════════════════════════════════

def _lca_ic(t_a: str, t_b: str, go_hierarchy, raw_ic: Dict[str, float]) -> float:
    """IC of the Least Common Ancestor of t_a and t_b."""
    anc_a = go_hierarchy.get_ancestors(t_a) | {t_a}
    anc_b = go_hierarchy.get_ancestors(t_b) | {t_b}
    common = anc_a & anc_b
    if not common:
        return 0.0
    return max(raw_ic.get(t, 0.0) for t in common)


def compute_lin_sim_matrix(
    go_terms: List[str],
    go_hierarchy,
    raw_ic: np.ndarray,
) -> np.ndarray:
    """
    Compute the Lin semantic similarity matrix [C, C].

    Lin_sim(i,j) = 2 * IC(LCA(i,j)) / (IC(i) + IC(j))

    Symmetric; diagonal = 1.0.
    Memory: C=1943 → ~15MB float32 (fine).
    """
    C = len(go_terms)
    ic_dict = {go_terms[i]: float(raw_ic[i]) for i in range(C)}

    # Pre-cache all ancestor sets
    print("  Caching ancestor sets...")
    for t in tqdm(go_terms, desc="  Ancestors"):
        go_hierarchy.get_ancestors(t)  # populates cache

    sim_matrix = np.zeros((C, C), dtype=np.float32)
    np.fill_diagonal(sim_matrix, 1.0)

    print(f"  Computing {C*(C-1)//2:,} Lin similarity pairs...")
    for i in tqdm(range(C), desc="  Lin sim rows"):
        t_i = go_terms[i]
        ic_i = ic_dict.get(t_i, 0.0)
        if ic_i == 0.0:
            continue
        for j in range(i + 1, C):
            t_j = go_terms[j]
            ic_j = ic_dict.get(t_j, 0.0)
            if ic_j == 0.0:
                continue
            denom = ic_i + ic_j
            if denom < 1e-10:
                continue
            lca_ic_val = _lca_ic(t_i, t_j, go_hierarchy, ic_dict)
            s = 2.0 * lca_ic_val / denom
            sim_matrix[i, j] = s
            sim_matrix[j, i] = s

    print(f"  Lin sim: mean={sim_matrix.mean():.4f}, "
          f"non-zero={np.count_nonzero(sim_matrix):,}/{C*C:,}")
    return sim_matrix


# ════════════════════════════════════════════════════════════════
#  Broad CC Ancestors (depth ≤ 3 from root)
# ════════════════════════════════════════════════════════════════

def find_broad_cc_ancestors(
    cc_terms: List[str],
    go_hierarchy,
    max_depth: int = 3,
    cc_root: str = 'GO:0005575',
) -> Tuple[List[int], np.ndarray]:
    """
    Find CC terms at depth ≤ max_depth from the CC root.

    Returns:
        broad_indices: list of indices into cc_terms for broad terms
        broad_map: [n_cc, n_broad] binary matrix where [i,j]=1 means
                   cc_terms[i] has broad_terms[j] as ancestor (or == it)
    """
    term_to_idx = {t: i for i, t in enumerate(cc_terms)}
    cc_set = set(cc_terms)

    # BFS from root to find terms at each depth
    depth: Dict[str, int] = {cc_root: 0}
    queue = [cc_root]
    # Build child-to-parent inverted as parent-to-children
    parent_to_children: Dict[str, List[str]] = defaultdict(list)
    for child, parents in go_hierarchy.child_to_parents.items():
        for p in parents:
            parent_to_children[p].append(child)

    visited = {cc_root}
    while queue:
        node = queue.pop(0)
        d = depth[node]
        for child in parent_to_children.get(node, []):
            if child not in visited:
                visited.add(child)
                depth[child] = d + 1
                queue.append(child)

    # Terms in our vocabulary at depth ≤ max_depth
    broad_terms = [t for t in cc_terms if t in depth and depth[t] <= max_depth]
    broad_indices = [term_to_idx[t] for t in broad_terms if t in term_to_idx]

    print(f"  Broad CC terms (depth≤{max_depth}): {len(broad_indices)} "
          f"out of {len(cc_terms)} total CC terms")

    # Build broad_map [n_cc, n_broad]
    n_cc = len(cc_terms)
    n_broad = len(broad_indices)
    broad_map = np.zeros((n_cc, n_broad), dtype=np.float32)

    for b_col, broad_idx in enumerate(broad_indices):
        broad_term = cc_terms[broad_idx]
        # Column b_col = 1 for broad_term itself and all its descendants in vocabulary
        for i, t in enumerate(cc_terms):
            ancestors_of_t = go_hierarchy.get_ancestors(t)
            if t == broad_term or broad_term in ancestors_of_t:
                broad_map[i, b_col] = 1.0

    print(f"  Broad map: {n_cc}×{n_broad}, density={broad_map.mean():.3f}")
    return broad_indices, broad_map


# ════════════════════════════════════════════════════════════════
#  Cross-Ontology Rules (empirical from training data)
# ════════════════════════════════════════════════════════════════

def extract_cobc_rules(
    annotations: Dict,
    mf_terms: List[str],
    bp_terms: List[str],
    cc_terms: List[str],
    split_ids: Set[str] = None,
    min_cooccurrence: int = 10,
    top_k: int = 50,
) -> Tuple[List[Tuple[int,int]], List[Tuple[int,int]]]:
    """
    Extract top cross-ontology coupling rules from training co-occurrences.

    For each (mf_term, cc_term) pair: count proteins that have both.
    Keep top_k pairs with count ≥ min_cooccurrence.

    Returns:
        mf_cc_rules: list of (mf_idx, cc_idx)
        mf_bp_rules: list of (mf_idx, bp_idx)
    """
    mf_to_idx = {t: i for i, t in enumerate(mf_terms)}
    bp_to_idx = {t: i for i, t in enumerate(bp_terms)}
    cc_to_idx = {t: i for i, t in enumerate(cc_terms)}

    mf_set = set(mf_terms)
    bp_set = set(bp_terms)
    cc_set = set(cc_terms)

    pid_list = list(annotations.keys())
    if split_ids:
        pid_list = [p for p in pid_list if p in split_ids]

    mf_cc_counts: Dict[Tuple[int,int], int] = defaultdict(int)
    mf_bp_counts: Dict[Tuple[int,int], int] = defaultdict(int)

    for pid in tqdm(pid_list, desc="  COBC rules"):
        mf = [t for t in annotations[pid].get('mf', []) if t in mf_set]
        bp = [t for t in annotations[pid].get('bp', []) if t in bp_set]
        cc = [t for t in annotations[pid].get('cc', []) if t in cc_set]
        for m in mf:
            for c in cc:
                mf_cc_counts[(mf_to_idx[m], cc_to_idx[c])] += 1
            for b in bp:
                mf_bp_counts[(mf_to_idx[m], bp_to_idx[b])] += 1

    # Filter and sort
    mf_cc_rules = sorted(
        [(k, v) for k, v in mf_cc_counts.items() if v >= min_cooccurrence],
        key=lambda x: -x[1]
    )[:top_k]

    mf_bp_rules = sorted(
        [(k, v) for k, v in mf_bp_counts.items() if v >= min_cooccurrence],
        key=lambda x: -x[1]
    )[:top_k]

    mf_cc_pairs = [r[0] for r in mf_cc_rules]
    mf_bp_pairs = [r[0] for r in mf_bp_rules]

    print(f"  COBC rules: MF→CC={len(mf_cc_pairs)}, MF→BP={len(mf_bp_pairs)}")
    return mf_cc_pairs, mf_bp_pairs


# ════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='v15 Preprocessing')
    parser.add_argument('--annot-file', type=str,
                        default='nrPDB-GO_2019.06.18_annot.tsv')
    parser.add_argument('--obo-file', type=str, default='go-basic.obo')
    parser.add_argument('--train-split', type=str,
                        default='nrPDB-GO_2019.06.18_train.txt',
                        help='Training split IDs file for IC computation')
    parser.add_argument('--output-dir', type=str, default='output_v15/preprocessing')
    parser.add_argument('--max-depth-broad-cc', type=int, default=3)
    parser.add_argument('--cobc-min-cooc', type=int, default=10)
    parser.add_argument('--cobc-top-k', type=int, default=50)
    parser.add_argument('--skip-lin-sim', action='store_true',
                        help='Skip Lin similarity computation (very slow for BP)')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Import GO hierarchy ──
    sys.path.insert(0, str(Path(__file__).parent))
    from go_hierarchy import GOHierarchy

    print("=" * 60)
    print("v15 Preprocessing")
    print("=" * 60)

    # Load hierarchy
    print("\n[1] Loading GO OBO...")
    go_hier = GOHierarchy(args.obo_file)

    # Load annotations
    print("\n[2] Loading annotations...")
    annotations, mf_terms, bp_terms, cc_terms = load_annotations(args.annot_file)

    # Load training split
    train_ids = load_split_ids(args.train_split)
    if not train_ids:
        print("  Warning: no training split found, using all annotations for IC")

    # Save vocabulary (so train_v15.py can reload in same order)
    vocab = {'mf': mf_terms, 'bp': bp_terms, 'cc': cc_terms}
    vocab_path = output_dir / 'vocabulary.json'
    with open(vocab_path, 'w') as f:
        json.dump(vocab, f)
    print(f"\n  Saved vocabulary → {vocab_path}")

    # ── IC weights ──
    print("\n[3] Computing IC weights...")
    ic_mf_norm, ic_mf_raw = compute_ic_weights(annotations, mf_terms, go_hier, train_ids)
    ic_bp_norm, ic_bp_raw = compute_ic_weights(annotations, bp_terms, go_hier, train_ids)
    ic_cc_norm, ic_cc_raw = compute_ic_weights(annotations, cc_terms, go_hier, train_ids)

    np.save(output_dir / 'ic_mf.npy', ic_mf_norm)
    np.save(output_dir / 'ic_bp.npy', ic_bp_norm)
    np.save(output_dir / 'ic_cc.npy', ic_cc_norm)
    print(f"  Saved IC weights → {output_dir}/ic_*.npy")

    # ── Lin similarity matrices ──
    if not args.skip_lin_sim:
        print("\n[4] Computing Lin similarity matrices...")
        print("  MF (489 × 489)...")
        lin_mf = compute_lin_sim_matrix(mf_terms, go_hier, ic_mf_raw)
        np.save(output_dir / 'lin_sim_mf.npy', lin_mf)
        del lin_mf

        print("  CC (320 × 320)...")
        lin_cc = compute_lin_sim_matrix(cc_terms, go_hier, ic_cc_raw)
        np.save(output_dir / 'lin_sim_cc.npy', lin_cc)
        del lin_cc

        print("  BP (1943 × 1943) — this may take 5-15 minutes...")
        lin_bp = compute_lin_sim_matrix(bp_terms, go_hier, ic_bp_raw)
        np.save(output_dir / 'lin_sim_bp.npy', lin_bp)
        del lin_bp

        print(f"  Saved Lin sim matrices → {output_dir}/lin_sim_*.npy")
    else:
        print("\n[4] Skipping Lin similarity computation (--skip-lin-sim)")

    # ── Broad CC ancestors ──
    print("\n[5] Finding broad CC ancestors...")
    broad_indices, broad_map = find_broad_cc_ancestors(
        cc_terms, go_hier, max_depth=args.max_depth_broad_cc
    )
    np.save(output_dir / 'broad_cc_indices.npy', np.array(broad_indices, dtype=np.int64))
    np.save(output_dir / 'broad_cc_map.npy', broad_map)
    # Save broad term IDs for reference
    broad_terms = [cc_terms[i] for i in broad_indices]
    with open(output_dir / 'broad_cc_terms.json', 'w') as f:
        json.dump(broad_terms, f, indent=2)
    print(f"  Saved broad CC artifacts → {output_dir}/broad_cc_*.npy")
    print(f"  Broad CC terms: {broad_terms[:10]}...")

    # ── COBC rules ──
    print("\n[6] Extracting cross-ontology coupling rules...")
    mf_cc_rules, mf_bp_rules = extract_cobc_rules(
        annotations, mf_terms, bp_terms, cc_terms,
        split_ids=train_ids,
        min_cooccurrence=args.cobc_min_cooc,
        top_k=args.cobc_top_k,
    )
    rules = {
        'mf_cc': [list(r) for r in mf_cc_rules],
        'mf_bp': [list(r) for r in mf_bp_rules],
    }
    rules_path = output_dir / 'cobc_rules.json'
    with open(rules_path, 'w') as f:
        json.dump(rules, f, indent=2)
    print(f"  Saved COBC rules → {rules_path}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("Preprocessing complete. Artifacts:")
    for p in sorted(output_dir.iterdir()):
        size = p.stat().st_size / 1024
        print(f"  {p.name:40s}  {size:8.1f} KB")
    print("=" * 60)


if __name__ == '__main__':
    main()
