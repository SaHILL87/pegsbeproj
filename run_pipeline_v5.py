"""
V5 Pipeline Runner - Complete workflow for pretrained embeddings experiment

This script runs the entire v5 pipeline:
1. Extract ESM-2 embeddings from PDB files
2. Generate v5 graphs with embeddings as node features
3. Train v5 model
4. Compare with v2 and make adoption decision

Usage:
    python run_pipeline_v5.py --all              # Run complete pipeline
    python run_pipeline_v5.py --extract          # Step 1: Extract embeddings only
    python run_pipeline_v5.py --graphs           # Step 2: Generate graphs only
    python run_pipeline_v5.py --train            # Step 3: Train model only
    python run_pipeline_v5.py --compare          # Step 4: Compare results only
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode != 0:
        print(f"\n❌ FAILED: {description}")
        return False
    
    print(f"\n✅ COMPLETED: {description}")
    return True


def check_prerequisites():
    """Check if all prerequisites are met."""
    print("Checking prerequisites...")
    
    # Check for ESM
    try:
        import esm
        print("  ✓ ESM package installed")
    except ImportError:
        print("  ✗ ESM package not found. Install with: pip install fair-esm")
        return False
    
    # Check for PyTorch Geometric
    try:
        import torch_geometric
        print("  ✓ PyTorch Geometric installed")
    except ImportError:
        print("  ✗ PyTorch Geometric not found")
        return False
    
    # Check for BioPython
    try:
        from Bio.PDB import PDBParser
        print("  ✓ BioPython installed")
    except ImportError:
        print("  ✗ BioPython not found")
        return False
    
    # Check for v2 test results (needed for comparison)
    v2_results = Path('output/checkpoints/test_results.json')
    if v2_results.exists():
        print("  ✓ v2 test results found")
    else:
        print("  ⚠ v2 test results not found (will skip comparison)")
    
    # Check for PDB files
    pdb_dir = Path('output/pdbs_subset')
    if pdb_dir.exists():
        pdb_count = len(list(pdb_dir.glob('*.pdb')) + list(pdb_dir.glob('*.cif')))
        print(f"  ✓ PDB directory found ({pdb_count} files)")
    else:
        print("  ✗ PDB directory not found: output/pdbs_subset")
        return False
    
    return True


def step_extract_embeddings(pdb_dir: str, output_dir: str, device: str):
    """Step 1: Extract ESM-2 embeddings."""
    return run_command(
        [
            sys.executable, 'extract_embeddings_v5.py',
            '--pdb_dir', pdb_dir,
            '--output_dir', output_dir,
            '--device', device,
            '--batch_save', '50'
        ],
        "Extract ESM-2 embeddings"
    )


def step_generate_graphs(pdb_dir: str, embedding_dir: str, output_dir: str):
    """Step 2: Generate v5 graphs."""
    return run_command(
        [
            sys.executable, 'pdb_to_pyg_v5.py',
            '--pdb_dir', pdb_dir,
            '--embedding_dir', embedding_dir,
            '--output_dir', output_dir
        ],
        "Generate v5 graphs with ESM-2 embeddings"
    )


def step_train_model(graphs_dir: str, checkpoint_dir: str, epochs: int):
    """Step 3: Train v5 model."""
    return run_command(
        [
            sys.executable, 'train_v5.py',
            '--graphs-dir', graphs_dir,
            '--checkpoint-dir', checkpoint_dir,
            '--epochs', str(epochs)
        ],
        "Train v5 model"
    )


def step_compare_results():
    """Step 4: Compare v2 and v5 results."""
    return run_command(
        [sys.executable, 'train_v5.py', '--compare'],
        "Compare v2 and v5 results"
    )


def run_full_pipeline(args):
    """Run the complete v5 pipeline."""
    start_time = datetime.now()
    
    print(f"\n{'#'*60}")
    print("V5 PIPELINE: Pretrained Residue Embeddings")
    print(f"{'#'*60}")
    print(f"Started: {start_time.isoformat()}")
    
    # Create output directory
    output_dir = Path('output_v5')
    output_dir.mkdir(exist_ok=True)
    
    # Configuration
    pdb_dir = args.pdb_dir
    embedding_dir = str(output_dir / 'embeddings')
    graphs_dir = str(output_dir / 'graphs_v5')
    checkpoint_dir = str(output_dir / 'checkpoints')
    
    # Pipeline steps
    steps = []
    
    if args.all or args.extract:
        success = step_extract_embeddings(pdb_dir, embedding_dir, args.device)
        steps.append(('Extract Embeddings', success))
        if not success and args.all:
            print("\n❌ Pipeline failed at embedding extraction")
            return False
    
    if args.all or args.graphs:
        success = step_generate_graphs(pdb_dir, embedding_dir, graphs_dir)
        steps.append(('Generate Graphs', success))
        if not success and args.all:
            print("\n❌ Pipeline failed at graph generation")
            return False
    
    if args.all or args.train:
        success = step_train_model(graphs_dir, checkpoint_dir, args.epochs)
        steps.append(('Train Model', success))
        if not success and args.all:
            print("\n❌ Pipeline failed at training")
            return False
    
    if args.all or args.compare:
        success = step_compare_results()
        steps.append(('Compare Results', success))
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\n{'#'*60}")
    print("PIPELINE SUMMARY")
    print(f"{'#'*60}")
    print(f"Duration: {duration}")
    print(f"\nSteps completed:")
    for step_name, success in steps:
        status = "✅" if success else "❌"
        print(f"  {status} {step_name}")
    
    # Save pipeline log
    log = {
        'start_time': start_time.isoformat(),
        'end_time': end_time.isoformat(),
        'duration_seconds': duration.total_seconds(),
        'steps': {name: success for name, success in steps},
        'config': {
            'pdb_dir': pdb_dir,
            'embedding_dir': embedding_dir,
            'graphs_dir': graphs_dir,
            'checkpoint_dir': checkpoint_dir,
            'epochs': args.epochs,
            'device': args.device
        }
    }
    
    with open(output_dir / 'pipeline_log.json', 'w') as f:
        json.dump(log, f, indent=2)
    
    return all(success for _, success in steps)


def main():
    parser = argparse.ArgumentParser(description='V5 Pipeline Runner')
    
    # Step selection
    parser.add_argument('--all', action='store_true',
                        help='Run complete pipeline')
    parser.add_argument('--extract', action='store_true',
                        help='Step 1: Extract ESM-2 embeddings')
    parser.add_argument('--graphs', action='store_true',
                        help='Step 2: Generate v5 graphs')
    parser.add_argument('--train', action='store_true',
                        help='Step 3: Train v5 model')
    parser.add_argument('--compare', action='store_true',
                        help='Step 4: Compare v2 and v5')
    
    # Configuration
    parser.add_argument('--pdb-dir', type=str, default='output/pdbs_subset',
                        help='Directory containing PDB files')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for ESM extraction (cuda/cpu)')
    parser.add_argument('--skip-prereq', action='store_true',
                        help='Skip prerequisite check')
    
    args = parser.parse_args()
    
    # If no step specified, show help
    if not any([args.all, args.extract, args.graphs, args.train, args.compare]):
        parser.print_help()
        print("\n[ERROR] Please specify at least one step (--all, --extract, --graphs, --train, --compare)")
        return 1
    
    # Check prerequisites
    if not args.skip_prereq:
        if not check_prerequisites():
            print("\n[ERROR] Prerequisites not met. Use --skip-prereq to override.")
            return 1
    
    # Run pipeline
    success = run_full_pipeline(args)
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
