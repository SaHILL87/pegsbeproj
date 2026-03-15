"""
Inference Script for ProteinGNN

Use a trained model to predict GO terms for new protein structures.

Usage:
    python predict.py --pdb_file protein.pdb --checkpoint checkpoints/run_*/best_model.pt
    python predict.py --pdb_dir new_pdbs --checkpoint checkpoints/run_*/best_model.pt
"""

import os
import argparse
import torch
import json
from pathlib import Path

from model import ProteinGNN
from pdb_to_pyg import process_pdb_file


def load_go_vocabulary(annotation_file: str) -> dict:
    """Load GO term vocabulary from annotation file."""
    with open(annotation_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    mf_terms = lines[1].strip().split('\t')
    mf_names = lines[3].strip().split('\t')
    bp_terms = lines[5].strip().split('\t')
    bp_names = lines[7].strip().split('\t')
    cc_terms = lines[9].strip().split('\t')
    cc_names = lines[11].strip().split('\t')
    
    return {
        'mf': {'terms': mf_terms, 'names': mf_names},
        'bp': {'terms': bp_terms, 'names': bp_names},
        'cc': {'terms': cc_terms, 'names': cc_names}
    }


def predict_single(
    model: torch.nn.Module,
    pdb_path: str,
    vocabulary: dict,
    device: torch.device,
    threshold: float = 0.5,
    top_k: int = 10
) -> dict:
    """
    Predict GO terms for a single PDB file.
    
    Args:
        model: Trained ProteinGNN model
        pdb_path: Path to PDB file
        vocabulary: GO term vocabulary
        device: Compute device
        threshold: Prediction threshold (default 0.5)
        top_k: Number of top predictions to return
        
    Returns:
        Dictionary with predictions for each ontology
    """
    # Convert PDB to graph
    with open(pdb_path, 'r') as f:
        pdb_content = f.read()
    
    result = process_pdb_file(pdb_path, threshold=8.0, device='cpu')
    
    if result is None:
        return {'error': f'Failed to process {pdb_path}'}
    
    graph = result['data'].to(device)
    
    # Create batch tensor (single graph)
    batch = torch.zeros(graph.num_nodes, dtype=torch.long, device=device)
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        mf_logits, bp_logits, cc_logits, embedding = model(
            graph.x, graph.edge_index, batch,
            graph.edge_attr if hasattr(graph, 'edge_attr') else None
        )
    
    # Convert to probabilities
    mf_probs = torch.sigmoid(mf_logits).squeeze().cpu().numpy()
    bp_probs = torch.sigmoid(bp_logits).squeeze().cpu().numpy()
    cc_probs = torch.sigmoid(cc_logits).squeeze().cpu().numpy()
    
    # Get predictions
    predictions = {
        'pdb_id': result['pdb_id'],
        'num_residues': graph.num_nodes,
        'mf': [],
        'bp': [],
        'cc': []
    }
    
    # MF predictions
    mf_indices = mf_probs.argsort()[::-1][:top_k]
    for idx in mf_indices:
        if mf_probs[idx] >= threshold or len(predictions['mf']) < 3:
            predictions['mf'].append({
                'term': vocabulary['mf']['terms'][idx],
                'name': vocabulary['mf']['names'][idx] if idx < len(vocabulary['mf']['names']) else '',
                'probability': float(mf_probs[idx])
            })
    
    # BP predictions
    bp_indices = bp_probs.argsort()[::-1][:top_k]
    for idx in bp_indices:
        if bp_probs[idx] >= threshold or len(predictions['bp']) < 3:
            predictions['bp'].append({
                'term': vocabulary['bp']['terms'][idx],
                'name': vocabulary['bp']['names'][idx] if idx < len(vocabulary['bp']['names']) else '',
                'probability': float(bp_probs[idx])
            })
    
    # CC predictions
    cc_indices = cc_probs.argsort()[::-1][:top_k]
    for idx in cc_indices:
        if cc_probs[idx] >= threshold or len(predictions['cc']) < 3:
            predictions['cc'].append({
                'term': vocabulary['cc']['terms'][idx],
                'name': vocabulary['cc']['names'][idx] if idx < len(vocabulary['cc']['names']) else '',
                'probability': float(cc_probs[idx])
            })
    
    return predictions


def main(args):
    """Main prediction function."""
    
    print("=" * 70)
    print("ProteinGNN GO Term Prediction")
    print("=" * 70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load vocabulary
    print(f"Loading GO vocabulary from {args.annotation_file}...")
    vocabulary = load_go_vocabulary(args.annotation_file)
    
    num_mf = len(vocabulary['mf']['terms'])
    num_bp = len(vocabulary['bp']['terms'])
    num_cc = len(vocabulary['cc']['terms'])
    
    print(f"Vocabulary: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    model = ProteinGNN(
        input_dim=20,
        hidden_dim=args.hidden_dim,
        num_mf_classes=num_mf,
        num_bp_classes=num_bp,
        num_cc_classes=num_cc
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded (trained for {checkpoint['epoch']} epochs)")
    
    # Get PDB files to process
    pdb_files = []
    if args.pdb_file:
        pdb_files.append(args.pdb_file)
    elif args.pdb_dir:
        pdb_dir = Path(args.pdb_dir)
        pdb_files = list(pdb_dir.glob('*.pdb')) + list(pdb_dir.glob('*.cif'))
    
    if not pdb_files:
        print("No PDB files found!")
        return
    
    print(f"\nProcessing {len(pdb_files)} PDB file(s)...")
    print("-" * 70)
    
    all_predictions = []
    
    for pdb_path in pdb_files:
        print(f"\nPredicting: {pdb_path}")
        
        predictions = predict_single(
            model, str(pdb_path), vocabulary, device,
            threshold=args.threshold, top_k=args.top_k
        )
        
        if 'error' in predictions:
            print(f"  Error: {predictions['error']}")
            continue
        
        all_predictions.append(predictions)
        
        # Print results
        print(f"  PDB ID: {predictions['pdb_id']}")
        print(f"  Residues: {predictions['num_residues']}")
        
        print(f"\n  Molecular Function (MF):")
        for pred in predictions['mf'][:5]:
            print(f"    {pred['term']} ({pred['probability']:.3f}): {pred['name'][:50]}")
        
        print(f"\n  Biological Process (BP):")
        for pred in predictions['bp'][:5]:
            print(f"    {pred['term']} ({pred['probability']:.3f}): {pred['name'][:50]}")
        
        print(f"\n  Cellular Component (CC):")
        for pred in predictions['cc'][:5]:
            print(f"    {pred['term']} ({pred['probability']:.3f}): {pred['name'][:50]}")
    
    # Save predictions
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(all_predictions, f, indent=2)
        print(f"\nPredictions saved to: {args.output}")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict GO terms for protein structures')
    
    # Input
    parser.add_argument('--pdb_file', type=str, default=None,
                        help='Path to single PDB file')
    parser.add_argument('--pdb_dir', type=str, default=None,
                        help='Directory containing PDB files')
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pt file)')
    parser.add_argument('--annotation_file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation file (for vocabulary)')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension (must match training)')
    
    # Prediction options
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Probability threshold for predictions')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top predictions per ontology')
    
    # Output
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for predictions')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')
    
    args = parser.parse_args()
    
    if not args.pdb_file and not args.pdb_dir:
        parser.error("Must specify either --pdb_file or --pdb_dir")
    
    main(args)
