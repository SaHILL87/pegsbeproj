"""
V4 Pipeline Runner - Enriched Physicochemical Node Features

This script runs the complete v4 pipeline:
1. Create PDB subset (configurable size: 1GB, 2GB, 3GB for 2x-3x more data)
2. Generate v4 graphs with 28-dim physicochemical features
3. Train v4 model
4. Evaluate and compare with v2 baseline

Usage:
    python run_pipeline_v4.py                           # Default 1GB subset
    python run_pipeline_v4.py --subset-size 2.0         # 2x more data (2GB subset)
    python run_pipeline_v4.py --subset-size 3.0         # 3x more data (3GB subset)
    python run_pipeline_v4.py --skip-subset             # Skip subset creation
    python run_pipeline_v4.py --skip-graph-gen          # Skip graph generation
    python run_pipeline_v4.py --eval-only               # Only evaluate existing model

V4 CHANGES FROM V2:
==================
- Node features: 28-dim (20 one-hot + 8 physicochemical) instead of 20-dim
- All other settings IDENTICAL to v2 baseline

Expected Improvements:
- MF Fmax: +0.03 to +0.08 
- Combined Fmax: >= 0.33 (from 0.30)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


def print_header(title: str, char: str = "="):
    """Print a formatted header."""
    print(f"\n{char * 70}")
    print(f" {title}")
    print(f"{char * 70}\n")


def check_pdbs_exist(pdb_dir: str) -> bool:
    """Check if PDB files exist."""
    pdb_path = Path(pdb_dir)
    pdb_files = list(pdb_path.glob("*.pdb")) + list(pdb_path.glob("*.cif"))
    return len(pdb_files) > 0


def check_v2_graphs_exist(graphs_dir: str) -> bool:
    """Check if v2 graphs exist (for conversion)."""
    graphs_path = Path(graphs_dir)
    index_file = graphs_path / "graph_index.json"
    batch_files = list(graphs_path.glob("graphs_batch_*.pt"))
    return index_file.exists() and len(batch_files) > 0


def check_v4_graphs_exist(graphs_dir: str) -> bool:
    """Check if v4 graphs have been generated."""
    graphs_path = Path(graphs_dir)
    index_file = graphs_path / "graph_index.json"
    
    if not index_file.exists():
        return False
    
    # Verify it's v4 (28-dim features)
    with open(index_file, 'r') as f:
        index_data = json.load(f)
    
    feature_dim = index_data.get('feature_dim', 20)
    return feature_dim == 28


def check_v4_model_exists(output_dir: str) -> bool:
    """Check if trained v4 model exists."""
    checkpoint_path = Path(output_dir) / "checkpoints" / "best.pt"
    return checkpoint_path.exists()


def check_subset_exists(subset_dir: str) -> bool:
    """Check if PDB subset already exists."""
    manifest_path = Path(subset_dir) / "subset_manifest.json"
    return manifest_path.exists()


def run_subset_creation(
    pdb_dir: str,
    annotation_file: str,
    output_dir: str,
    target_size_gb: float = 1.0,
    seed: int = 42
):
    """
    Step 1: Create PDB subset with configurable size.
    
    Reuses the logic from subset_sampler.py (same as run_pipeline.py).
    
    Args:
        pdb_dir: Directory containing all PDB files
        annotation_file: Path to GO annotation TSV
        output_dir: Output directory for subset PDB files
        target_size_gb: Target size (1.0 = ~1500 PDBs, 2.0 = ~3000 PDBs, 3.0 = ~4500 PDBs)
        seed: Random seed for reproducibility
    """
    print_header(f"Step 1: Create PDB Subset ({target_size_gb:.1f} GB)")
    
    from subset_sampler import create_pdb_subset
    
    start_time = time.time()
    
    manifest = create_pdb_subset(
        pdb_dir=pdb_dir,
        annotation_file=annotation_file,
        output_dir=output_dir,
        target_size_gb=target_size_gb,
        copy_files=True,
        seed=seed
    )
    
    elapsed = time.time() - start_time
    
    print(f"\nPDB subset created in {elapsed/60:.1f} minutes")
    print(f"Selected {manifest['statistics']['num_selected']} PDB files")
    print(f"Total size: {manifest['statistics']['total_size_gb']:.2f} GB")
    print(f"GO term coverage: {manifest['statistics']['term_coverage_pct']:.1f}%")
    print(f"Number of chains: {manifest['statistics']['num_chains']}")
    
    return manifest


def run_graph_generation(
    pdb_subset_dir: str,
    v4_output_dir: str,
    workers: int = 4
):
    """
    Step 2: Generate v4 graphs from the PDB subset.
    
    Uses pdb_to_pyg_v4.py to convert PDB files to graphs with 28-dim features.
    """
    print_header("Step 2: Generate V4 Graphs (28-dim Features)")
    
    print(f"Generating v4 graphs from subset: {pdb_subset_dir}")
    
    from pdb_to_pyg_v4 import convert_pdb_to_graphs_v4
    
    start_time = time.time()
    
    convert_pdb_to_graphs_v4(
        pdb_dir=pdb_subset_dir,
        output_dir=v4_output_dir,
        threshold=10.0,       # SAME AS V2
        max_neighbors=30,     # SAME AS V2
        min_nodes=10,         # SAME AS V2
        max_nodes=1000,       # SAME AS V2
        batch_size=100,       # SAME AS V2
        num_workers=workers,
        resume=True
    )
    
    elapsed = time.time() - start_time
    print(f"\nGraph conversion completed in {elapsed/60:.1f} minutes")



def run_training(
    graphs_dir: str,
    annotation_file: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 4,
    resume: bool = False
):
    """Run v4 model training."""
    print_header("Step 2: Train V4 Model")
    
    from train_v4 import train_v4_model
    
    resume_path = None
    if resume:
        checkpoint_path = Path(output_dir) / "checkpoints" / "latest.pt"
        if checkpoint_path.exists():
            resume_path = str(checkpoint_path)
            print(f"Resuming from: {resume_path}")
    
    history, test_metrics = train_v4_model(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        output_dir=output_dir,
        batch_size=batch_size,          # SAME AS V2
        hidden_channels=128,             # SAME AS V2
        num_epochs=epochs,               # SAME AS V2
        learning_rate=0.001,             # SAME AS V2
        gradient_accumulation=8,         # SAME AS V2
        resume_from=resume_path,
        max_nodes=1000,
        max_edges=20000,
        use_amp=False
    )
    
    return test_metrics


def run_evaluation(output_dir: str, graphs_dir: str, annotation_file: str):
    """Run evaluation on existing model."""
    print_header("Evaluate V4 Model")
    
    import torch
    import numpy as np
    from tqdm import tqdm
    
    from model_v4 import create_v4_model
    from dataset_v4 import get_v4_dataloaders
    from train_v2 import compute_metrics, compute_fmax
    
    # Load test data
    _, _, test_loader, train_dataset = get_v4_dataloaders(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        batch_size=4,
        num_workers=0
    )
    
    # Create model
    model = create_v4_model(
        num_mf=train_dataset.num_mf,
        num_bp=train_dataset.num_bp,
        num_cc=train_dataset.num_cc
    )
    
    # Load checkpoint
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = Path(output_dir) / "checkpoints" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Evaluate
    test_preds_mf, test_preds_bp, test_preds_cc = [], [], []
    test_labels_mf, test_labels_bp, test_labels_cc = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            batch = batch.to(device)
            mf_logits, bp_logits, cc_logits = model(
                batch.x, batch.edge_index, batch.batch, batch.edge_attr
            )
            
            test_preds_mf.append(torch.sigmoid(mf_logits).cpu().numpy())
            test_preds_bp.append(torch.sigmoid(bp_logits).cpu().numpy())
            test_preds_cc.append(torch.sigmoid(cc_logits).cpu().numpy())
            
            test_labels_mf.append(batch.y_mf.cpu().numpy())
            test_labels_bp.append(batch.y_bp.cpu().numpy())
            test_labels_cc.append(batch.y_cc.cpu().numpy())
    
    # Compute metrics
    test_preds_mf = np.concatenate(test_preds_mf, axis=0)
    test_preds_bp = np.concatenate(test_preds_bp, axis=0)
    test_preds_cc = np.concatenate(test_preds_cc, axis=0)
    
    test_labels_mf = np.concatenate(test_labels_mf, axis=0)
    test_labels_bp = np.concatenate(test_labels_bp, axis=0)
    test_labels_cc = np.concatenate(test_labels_cc, axis=0)
    
    test_metrics = {}
    
    for name, pred, label in [
        ('mf', test_preds_mf, test_labels_mf),
        ('bp', test_preds_bp, test_labels_bp),
        ('cc', test_preds_cc, test_labels_cc)
    ]:
        m = compute_metrics(label, pred)
        for k, v in m.items():
            test_metrics[f'{name}_{k}'] = v
        fmax, best_thresh = compute_fmax(label, pred)
        test_metrics[f'{name}_fmax'] = fmax
        test_metrics[f'{name}_best_thresh'] = best_thresh
    
    test_all_preds = np.concatenate([test_preds_mf, test_preds_bp, test_preds_cc], axis=1)
    test_all_labels = np.concatenate([test_labels_mf, test_labels_bp, test_labels_cc], axis=1)
    test_combined = compute_metrics(test_all_labels, test_all_preds)
    test_metrics['combined_micro_f1'] = test_combined['micro_f1']
    test_metrics['combined_auprc'] = test_combined['micro_auprc']
    test_combined_fmax, test_combined_thresh = compute_fmax(test_all_labels, test_all_preds)
    test_metrics['combined_fmax'] = test_combined_fmax
    test_metrics['combined_best_thresh'] = test_combined_thresh
    
    return test_metrics


def generate_comparison_report(v4_metrics: dict, output_dir: str):
    """Generate comparison report between v4 and v2 baseline."""
    print_header("Step 3: Generate Comparison Report")
    
    # V2 baseline results
    v2_baseline = {
        'mf_fmax': 0.36,
        'bp_fmax': 0.27,
        'cc_fmax': 0.36,
        'combined_fmax': 0.30,
        'combined_auprc': 0.28  # Approximate
    }
    
    # Calculate improvements
    mf_improvement = v4_metrics['mf_fmax'] - v2_baseline['mf_fmax']
    bp_improvement = v4_metrics['bp_fmax'] - v2_baseline['bp_fmax']
    cc_improvement = v4_metrics['cc_fmax'] - v2_baseline['cc_fmax']
    combined_improvement = v4_metrics['combined_fmax'] - v2_baseline['combined_fmax']
    
    # Print results
    print("\n" + "=" * 70)
    print("V4 vs V2 COMPARISON RESULTS")
    print("=" * 70)
    
    print(f"\n{'Metric':<15} {'V2':<10} {'V4':<10} {'Change':<12} {'Status':<10}")
    print("-" * 55)
    
    def status_emoji(change, threshold=0.02):
        if change >= threshold:
            return "BETTER"
        elif change >= 0:
            return "SIMILAR"
        else:
            return "WORSE"
    
    print(f"{'MF Fmax':<15} {v2_baseline['mf_fmax']:<10.4f} {v4_metrics['mf_fmax']:<10.4f} {mf_improvement:+.4f}       {status_emoji(mf_improvement)}")
    print(f"{'BP Fmax':<15} {v2_baseline['bp_fmax']:<10.4f} {v4_metrics['bp_fmax']:<10.4f} {bp_improvement:+.4f}       {status_emoji(bp_improvement)}")
    print(f"{'CC Fmax':<15} {v2_baseline['cc_fmax']:<10.4f} {v4_metrics['cc_fmax']:<10.4f} {cc_improvement:+.4f}       {status_emoji(cc_improvement)}")
    print("-" * 55)
    print(f"{'Combined Fmax':<15} {v2_baseline['combined_fmax']:<10.4f} {v4_metrics['combined_fmax']:<10.4f} {combined_improvement:+.4f}       {status_emoji(combined_improvement)}")
    
    # Decision
    print("\n" + "=" * 70)
    print("DECISION")
    print("=" * 70)
    
    meets_threshold = (mf_improvement >= 0.02 or combined_improvement >= 0.02)
    
    if meets_threshold:
        print("\n  KEEP V4: Physicochemical features provide improvement!")
        print(f"  - MF improvement: {mf_improvement:+.4f}")
        print(f"  - Combined improvement: {combined_improvement:+.4f}")
        verdict = "KEEP"
    elif combined_improvement >= 0:
        print("\n  MARGINAL: V4 shows slight improvement, consider keeping")
        print(f"  - Improvement below threshold (0.02)")
        print(f"  - MF: {mf_improvement:+.4f}, Combined: {combined_improvement:+.4f}")
        verdict = "MARGINAL"
    else:
        print("\n  REVERT TO V2: V4 did not improve performance")
        print(f"  - MF change: {mf_improvement:+.4f}")
        print(f"  - Combined change: {combined_improvement:+.4f}")
        verdict = "REVERT"
    
    # Save detailed report
    report_path = Path(output_dir) / "v4_comparison_report.json"
    report = {
        'timestamp': datetime.now().isoformat(),
        'v2_baseline': v2_baseline,
        'v4_results': {k: float(v) if hasattr(v, '__float__') else v 
                       for k, v in v4_metrics.items()},
        'improvements': {
            'mf_fmax': float(mf_improvement),
            'bp_fmax': float(bp_improvement),
            'cc_fmax': float(cc_improvement),
            'combined_fmax': float(combined_improvement)
        },
        'verdict': verdict
    }
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nDetailed report saved to: {report_path}")
    
    return verdict


def main():
    parser = argparse.ArgumentParser(
        description='Run complete V4 pipeline with physicochemical features',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default 1GB subset (same as original)
    python run_pipeline_v4.py

    # 2x more data (2GB subset = ~3000 PDBs)
    python run_pipeline_v4.py --subset-size 2.0

    # 3x more data (3GB subset = ~4500 PDBs)
    python run_pipeline_v4.py --subset-size 3.0

    # Skip subset creation, use existing subset
    python run_pipeline_v4.py --skip-subset --subset-size 2.0

    # Skip all graph generation (use existing v4 graphs)
    python run_pipeline_v4.py --skip-graph-gen

    # Only evaluate existing model
    python run_pipeline_v4.py --eval-only
        """
    )
    
    # Directories
    parser.add_argument('--pdb-dir', type=str, default='pdbs',
                        help='Directory containing all PDB files')
    parser.add_argument('--output-dir', type=str, default='output_v4',
                        help='Base output directory for model, checkpoints, etc.')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    
    # Subset size control (key new feature!)
    parser.add_argument('--subset-size', type=float, default=1.0,
                        help='PDB subset size in GB (1.0=default, 2.0=2x data, 3.0=3x data)')
    
    # Pipeline control
    parser.add_argument('--skip-subset', action='store_true',
                        help='Skip subset creation (use existing subset)')
    parser.add_argument('--skip-graph-gen', action='store_true',
                        help='Skip graph generation (use existing v4 graphs)')
    parser.add_argument('--eval-only', action='store_true',
                        help='Only evaluate existing model')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from checkpoint')
    
    # Training params
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of workers for graph generation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for subset sampling')
    
    args = parser.parse_args()
    
    # Derive output paths based on subset size
    subset_suffix = f"_{args.subset_size:.0f}gb" if args.subset_size != 1.0 else ""
    pdb_subset_dir = f"{args.output_dir}/pdbs_subset{subset_suffix}"
    graphs_dir = f"{args.output_dir}/graphs_v4{subset_suffix}"
    
    # Print configuration
    print_header("V4 Pipeline - Enriched Physicochemical Features", "=")
    print("Configuration:")
    print(f"  PDB source directory: {args.pdb_dir}")
    print(f"  Annotation file: {args.annotation_file}")
    print(f"  Subset size: {args.subset_size:.1f} GB  {'<-- 2x data!' if args.subset_size >= 2.0 else ''}")
    print(f"  PDB subset directory: {pdb_subset_dir}")
    print(f"  V4 graphs directory: {graphs_dir}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Skip subset: {args.skip_subset}")
    print(f"  Skip graph gen: {args.skip_graph_gen}")
    print(f"  Eval only: {args.eval_only}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    
    start_time = time.time()
    
    # Step 1: Create PDB subset (configurable size)
    if not args.eval_only and not args.skip_graph_gen:
        if args.skip_subset:
            if not check_subset_exists(pdb_subset_dir):
                print(f"\nERROR: --skip-subset specified but subset not found at {pdb_subset_dir}")
                print("Run subset creation first or remove --skip-subset")
                sys.exit(1)
            print(f"\nSkipping subset creation (using existing subset at {pdb_subset_dir})")
        else:
            run_subset_creation(
                pdb_dir=args.pdb_dir,
                annotation_file=args.annotation_file,
                output_dir=pdb_subset_dir,
                target_size_gb=args.subset_size,
                seed=args.seed
            )
    
    # Step 2: Generate v4 graphs from subset
    if not args.eval_only:
        if args.skip_graph_gen:
            if not check_v4_graphs_exist(graphs_dir):
                print(f"\nERROR: --skip-graph-gen specified but v4 graphs not found at {graphs_dir}")
                print("Run graph generation first or remove --skip-graph-gen")
                sys.exit(1)
            print(f"\nSkipping graph generation (using existing graphs at {graphs_dir})")
        else:
            run_graph_generation(
                pdb_subset_dir=pdb_subset_dir,
                v4_output_dir=graphs_dir,
                workers=args.workers
            )
    
    # Verify graphs exist
    if not check_v4_graphs_exist(graphs_dir):
        print(f"\nERROR: V4 graphs not found at {graphs_dir}")
        print("Run graph generation first")
        sys.exit(1)
    
    # Step 3: Training or Evaluation
    if args.eval_only:
        if not check_v4_model_exists(args.output_dir):
            print(f"\nERROR: No trained model found at {args.output_dir}")
            print("Train the model first or remove --eval-only")
            sys.exit(1)
        
        test_metrics = run_evaluation(
            output_dir=args.output_dir,
            graphs_dir=graphs_dir,
            annotation_file=args.annotation_file
        )
    else:
        test_metrics = run_training(
            graphs_dir=graphs_dir,
            annotation_file=args.annotation_file,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            resume=args.resume
        )
    
    # Step 4: Generate comparison report
    verdict = generate_comparison_report(test_metrics, args.output_dir)
    
    # Summary
    total_time = time.time() - start_time
    print_header("Pipeline Complete", "=")
    print(f"Total time: {total_time / 60:.1f} minutes")
    print(f"Subset size: {args.subset_size:.1f} GB")
    print(f"Verdict: {verdict}")
    print(f"\nResults saved to: {args.output_dir}")
    
    if verdict == "KEEP":
        print("\nNext steps:")
        print("  1. V4 features improve performance - use model_v4.py for inference")
        print("  2. Document results in docs/V4_EXPERIMENT.md")
        print("  3. Consider adding more physicochemical features")
    elif verdict == "MARGINAL":
        print("\nNext steps:")
        print("  1. Consider more epochs or hyperparameter tuning")
        print("  2. Try different physicochemical features")
        print("  3. Evaluate statistical significance")
    else:
        print("\nNext steps:")
        print("  1. Revert to v2 baseline (model_stable.py)")
        print("  2. Document negative result")
        print("  3. Try alternative feature engineering approaches")


if __name__ == '__main__':
    main()

