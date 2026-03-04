"""
GO DAG (Directed Acyclic Graph) Parser

Parses go-basic.obo to extract the ontology hierarchy (is_a relationships).
Builds child→parent edge indices aligned to the GO term vocabulary from
GOAnnotationParser, for use in the HPUGO HierarchicalDAGConstraint.

Usage:
    python go_dag.py go-basic.obo
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch


def parse_go_obo(obo_path: str) -> Dict[str, dict]:
    """
    Parse a GO OBO file into a dictionary.
    
    Args:
        obo_path: path to go-basic.obo
    
    Returns:
        dict: {GO_ID: {'name': str, 'namespace': str, 'is_a': [parent_ids], 'is_obsolete': bool}}
    """
    terms = {}
    current_term = None
    
    with open(obo_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            if line == '[Term]':
                current_term = {
                    'name': '',
                    'namespace': '',
                    'is_a': [],
                    'is_obsolete': False,
                }
                continue
            
            if line == '' or line.startswith('['):
                if current_term is not None and 'id' in current_term:
                    terms[current_term['id']] = current_term
                current_term = None
                continue
            
            if current_term is None:
                continue
            
            if line.startswith('id: '):
                current_term['id'] = line[4:].strip()
            elif line.startswith('name: '):
                current_term['name'] = line[6:].strip()
            elif line.startswith('namespace: '):
                current_term['namespace'] = line[11:].strip()
            elif line.startswith('is_a: '):
                # Format: "is_a: GO:0003674 ! molecular_function"
                parent_id = line[6:].split('!')[0].strip()
                current_term['is_a'].append(parent_id)
            elif line.startswith('is_obsolete: true'):
                current_term['is_obsolete'] = True
    
    # Handle last term
    if current_term is not None and 'id' in current_term:
        terms[current_term['id']] = current_term
    
    # Filter out obsolete terms
    active_terms = {k: v for k, v in terms.items() if not v.get('is_obsolete', False)}
    
    return active_terms


def build_hierarchy_edges(
    go_terms: List[str],
    go_to_idx: Dict[str, int],
    obo_data: Dict[str, dict],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build child→parent edge index for a set of GO terms.
    
    Only includes edges where BOTH child and parent are in the vocabulary.
    
    Args:
        go_terms: ordered list of GO term IDs in the vocabulary
        go_to_idx: mapping from GO term ID to index
        obo_data: parsed OBO data from parse_go_obo()
    
    Returns:
        (child_indices, parent_indices): LongTensors of shape [num_edges]
        If no hierarchy edges found, returns empty tensors of shape [0]
    """
    vocab_set = set(go_terms)
    child_list = []
    parent_list = []
    
    for term_id in go_terms:
        if term_id not in obo_data:
            continue
        
        for parent_id in obo_data[term_id].get('is_a', []):
            if parent_id in vocab_set:
                child_list.append(go_to_idx[term_id])
                parent_list.append(go_to_idx[parent_id])
    
    if child_list:
        child_idx = torch.tensor(child_list, dtype=torch.long)
        parent_idx = torch.tensor(parent_list, dtype=torch.long)
    else:
        child_idx = torch.zeros(0, dtype=torch.long)
        parent_idx = torch.zeros(0, dtype=torch.long)
    
    return child_idx, parent_idx


def build_all_hierarchy_edges(
    parser,
    obo_data: Dict[str, dict],
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Build hierarchy edges for all three ontologies (MF, BP, CC).
    
    Args:
        parser: GOAnnotationParser or MultiChainAnnotationParser with term lists
        obo_data: parsed OBO data
    
    Returns:
        dict with keys 'mf', 'bp', 'cc', each mapping to (child_idx, parent_idx)
    """
    edges = {}
    
    for ont_name, terms, to_idx in [
        ('mf', parser.mf_terms, parser.mf_to_idx),
        ('bp', parser.bp_terms, parser.bp_to_idx),
        ('cc', parser.cc_terms, parser.cc_to_idx),
    ]:
        child_idx, parent_idx = build_hierarchy_edges(terms, to_idx, obo_data)
        edges[ont_name] = (child_idx, parent_idx)
        print(f"  {ont_name.upper()}: {len(child_idx)} hierarchy edges "
              f"among {len(terms)} terms")
    
    return edges


def compute_label_frequencies(
    parser,
    graph_ids: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute label frequency (prior) for each GO term from training data.
    
    freq_t = (number of positives for term t) / (total proteins)
    
    Args:
        parser: annotation parser
        graph_ids: subset of IDs (training set). If None, use all.
    
    Returns:
        dict with keys 'mf', 'bp', 'cc', each a float tensor of shape [num_terms]
    """
    if graph_ids is None:
        graph_ids = parser.get_graph_ids()
    
    n = len(graph_ids)
    if n == 0:
        return {
            'mf': torch.ones(parser.num_mf) * 0.5,
            'bp': torch.ones(parser.num_bp) * 0.5,
            'cc': torch.ones(parser.num_cc) * 0.5,
        }
    
    mf_sum = torch.zeros(parser.num_mf)
    bp_sum = torch.zeros(parser.num_bp)
    cc_sum = torch.zeros(parser.num_cc)
    
    for gid in graph_ids:
        if parser.has_annotation(gid):
            mf, bp, cc = parser.get_labels(gid)
            mf_sum += mf
            bp_sum += bp
            cc_sum += cc
    
    # Clamp to avoid 0 or 1
    eps = 1e-4
    mf_freq = (mf_sum / n).clamp(eps, 1.0 - eps)
    bp_freq = (bp_sum / n).clamp(eps, 1.0 - eps)
    cc_freq = (cc_sum / n).clamp(eps, 1.0 - eps)
    
    return {'mf': mf_freq, 'bp': bp_freq, 'cc': cc_freq}


if __name__ == '__main__':
    import sys
    
    obo_path = sys.argv[1] if len(sys.argv) > 1 else 'go-basic.obo'
    
    if not Path(obo_path).exists():
        print(f"OBO file not found: {obo_path}")
        sys.exit(1)
    
    print(f"Parsing {obo_path}...")
    obo_data = parse_go_obo(obo_path)
    
    # Count by namespace
    ns_counts = defaultdict(int)
    edge_counts = defaultdict(int)
    for term_id, info in obo_data.items():
        ns = info.get('namespace', 'unknown')
        ns_counts[ns] += 1
        edge_counts[ns] += len(info.get('is_a', []))
    
    print(f"\nParsed {len(obo_data)} active GO terms:")
    for ns, count in sorted(ns_counts.items()):
        print(f"  {ns}: {count} terms, {edge_counts[ns]} is_a edges")
    
    print("\n[OK] GO DAG parser working correctly.")
