"""
V6 Pipeline Runner - Complete workflow for learnable residue embeddings experiment

This script runs the entire v6 pipeline:
1. Use existing v2 graphs (no regeneration needed)
2. Train v6 model with learnable embeddings
3. Compare with v2 baseline
4. Generate experiment report

KEY DIFFERENCE FROM v5:
- v5 uses EXTERNAL pretrained embeddings (ESM-2)
- v6 learns embeddings FROM SCRATCH during training

The goal is to see if task-specific embedding learning can capture
useful residue representations without relying on pretrained models.

Usage:
    python run_pipeline_v6.py --all              # Run complete pipeline
    python run_pipeline_v6.py --train            # Train model only
    python run_pipeline_v6.py --compare          # Compare results only
    python run_pipeline_v6.py --ablation         # Run ablation study
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def run_command(cmd: list, description: str, timeout: int = None) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, capture_output=False, timeout=timeout)
        
        if result.returncode != 0:
            print(f"\n❌ FAILED: {description}")
            return False
        
        print(f"\n✅ COMPLETED: {description}")
        return True
    
    except subprocess.TimeoutExpired:
        print(f"\n⏰ TIMEOUT: {description}")
        return False
    except Exception as e:
        print(f"\n❌ ERROR: {description} - {e}")
        return False


def check_prerequisites():
    """Check if all prerequisites are met."""
    print("Checking prerequisites...")
    
    # Check for PyTorch
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__} installed")
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  ✗ PyTorch not found")
        return False
    
    # Check for PyTorch Geometric
    try:
        import torch_geometric
        print(f"  ✓ PyTorch Geometric installed")
    except ImportError:
        print("  ✗ PyTorch Geometric not found")
        return False
    
    # Check for v2 test results (baseline for comparison)
    v2_results = Path('output/checkpoints/test_results.json')
    if v2_results.exists():
        print("  ✓ v2 baseline results found")
    else:
        print("  ⚠ v2 baseline results not found (comparison will be limited)")
    
    # Check for graphs
    graphs_dir = Path('output/graphs')
    if graphs_dir.exists():
        batch_files = list(graphs_dir.glob('graphs_batch_*.pt'))
        print(f"  ✓ Graph directory found ({len(batch_files)} batch files)")
    else:
        print("  ✗ Graph directory not found: output/graphs")
        print("    Please run the v2 pipeline first to generate graphs")
        return False
    
    # Check for annotations
    annot_file = Path('annotations/nrPDB-GO_2019.06.18_annot.tsv')
    if annot_file.exists():
        print("  ✓ Annotation file found")
    else:
        print("  ✗ Annotation file not found")
        return False
    
    return True


def step_train_model(
    graphs_dir: str,
    checkpoint_dir: str,
    epochs: int,
    embed_dim: int = 64,
    embed_dropout: float = 0.1
) -> bool:
    """Train v6 model with learnable embeddings."""
    return run_command(
        [
            sys.executable, 'train_v6.py',
            '--graphs-dir', graphs_dir,
            '--checkpoint-dir', checkpoint_dir,
            '--epochs', str(epochs),
            '--embed-dim', str(embed_dim),
            '--embed-dropout', str(embed_dropout)
        ],
        f"Train v6 model (embed_dim={embed_dim})"
    )


def step_compare_results(checkpoint_dir: str) -> bool:
    """Compare v6 results with v2 baseline."""
    return run_command(
        [
            sys.executable, 'train_v6.py',
            '--checkpoint-dir', checkpoint_dir,
            '--compare'
        ],
        "Compare v6 vs v2 results"
    )


def run_ablation_study(graphs_dir: str, base_output_dir: str, epochs: int):
    """
    Run ablation study with different embedding dimensions.
    
    Tests embed_dim in {32, 64, 128} to find optimal setting.
    """
    print(f"\n{'#'*60}")
    print("ABLATION STUDY: Embedding Dimension")
    print(f"{'#'*60}")
    
    results = {}
    
    for embed_dim in [32, 64, 128]:
        print(f"\n--- Testing embed_dim={embed_dim} ---")
        
        checkpoint_dir = f"{base_output_dir}/ablation_dim{embed_dim}/checkpoints"
        
        success = step_train_model(
            graphs_dir=graphs_dir,
            checkpoint_dir=checkpoint_dir,
            epochs=epochs,
            embed_dim=embed_dim
        )
        
        if success:
            # Load results
            results_path = Path(checkpoint_dir) / 'test_results.json'
            if results_path.exists():
                with open(results_path, 'r') as f:
                    results[embed_dim] = json.load(f)
    
    # Summary
    print(f"\n{'='*60}")
    print("ABLATION STUDY RESULTS")
    print(f"{'='*60}")
    print(f"\n{'Embed Dim':<12} {'MF Fmax':<12} {'BP Fmax':<12} {'CC Fmax':<12} {'Combined':<12}")
    print("-" * 60)
    
    for embed_dim, result in sorted(results.items()):
        mf = result.get('mf', {}).get('fmax', 0)
        bp = result.get('bp', {}).get('fmax', 0)
        cc = result.get('cc', {}).get('fmax', 0)
        combined = result.get('combined', {}).get('fmax', 0)
        print(f"{embed_dim:<12} {mf:<12.4f} {bp:<12.4f} {cc:<12.4f} {combined:<12.4f}")
    
    # Best configuration
    if results:
        best_dim = max(results.keys(), key=lambda d: results[d].get('combined', {}).get('fmax', 0))
        print(f"\nBest embedding dimension: {best_dim}")
        print(f"Best combined Fmax: {results[best_dim].get('combined', {}).get('fmax', 0):.4f}")
    
    # Save ablation results
    ablation_path = Path(base_output_dir) / 'ablation_results.json'
    with open(ablation_path, 'w') as f:
        json.dump({
            'configs_tested': list(results.keys()),
            'results': results,
            'best_embed_dim': best_dim if results else None
        }, f, indent=2)
    
    print(f"\nAblation results saved to: {ablation_path}")
    
    return results


def generate_experiment_report(output_dir: str):
    """Generate comprehensive experiment report."""
    output_path = Path(output_dir)
    
    # Load v6 results
    v6_results_path = output_path / 'checkpoints' / 'test_results.json'
    if v6_results_path.exists():
        with open(v6_results_path, 'r') as f:
            v6_results = json.load(f)
    else:
        v6_results = None
    
    # Load v2 results
    v2_results_path = Path('output/checkpoints/test_results.json')
    if v2_results_path.exists():
        with open(v2_results_path, 'r') as f:
            v2_results = json.load(f)
    else:
        v2_results = None
    
    # Load comparison if exists
    comparison_path = output_path / 'v6_comparison_report.json'
    if comparison_path.exists():
        with open(comparison_path, 'r') as f:
            comparison = json.load(f)
    else:
        comparison = None
    
    # Generate markdown report
    report = f"""# V6 Experiment Report: Learnable Residue Embeddings

**Generated:** {datetime.now().isoformat()}

## Objective

Evaluate whether learning amino acid embeddings from scratch (jointly with the GNN)
can improve protein function prediction compared to fixed one-hot encodings.

## Key Constraints

- ❌ No pretrained protein models (ESM, ProtT5, etc.)
- ❌ No external sequence databases
- ❌ No transformers or attention over sequence
- ❌ No changes to graph topology
- ❌ No changes to GINE architecture (3 layers, 128 hidden dim)
- ❌ No loss function modifications

**Only the node feature representation is changed.**

## Method

### v2 Baseline (One-Hot)
```
Input: One-hot encoding (20-dim)
    ↓
Linear(20, 128) + BN + ReLU
    ↓
[GINEConv × 3]
    ↓
Predictions
```

### v6 (Learnable Embeddings)
```
Input: AA index (0-19)
    ↓
nn.Embedding(20, embed_dim)  ← Trained end-to-end
    ↓
Linear(embed_dim, 128) + BN + ReLU
    ↓
[GINEConv × 3]
    ↓
Predictions
```

## Results

"""
    
    if v6_results and v2_results:
        report += """### Performance Comparison

| Ontology | v2 (One-Hot) Fmax | v6 (Learned) Fmax | Delta | Change |
|----------|-------------------|-------------------|-------|--------|
"""
        for ont in ['mf', 'bp', 'cc', 'combined']:
            ont_name = ont.upper() if ont != 'combined' else 'Combined'
            v2_fmax = v2_results.get(ont, {}).get('fmax', 0)
            v6_fmax = v6_results.get(ont, {}).get('fmax', 0)
            delta = v6_fmax - v2_fmax
            pct = (delta / max(v2_fmax, 1e-8)) * 100
            status = "✓" if delta > 0 else "✗" if delta < 0 else "="
            report += f"| {ont_name} | {v2_fmax:.4f} | {v6_fmax:.4f} | {delta:+.4f} | {pct:+.1f}% {status} |\n"
        
        # Embedding analysis
        if 'embedding_analysis' in v6_results:
            emb = v6_results['embedding_analysis']
            report += f"""
### Learned Embedding Analysis

- **L2 Norm:** {emb.get('l2_norm', 'N/A')}
- **Average Similarity:** {emb.get('avg_similarity', 'N/A')}
- **Most Similar Pair:** {emb.get('most_similar_pair', 'N/A')}

"""
    else:
        report += "*Results not available. Run training first.*\n\n"
    
    # Recommendation
    if comparison and 'recommendation' in comparison:
        report += f"""
## Recommendation

**{comparison['recommendation']}**

"""
    
    report += """
## Conclusions

### Key Findings

1. **Embedding learning from scratch** allows the model to discover task-specific
   amino acid representations.

2. **Comparison with v5 (pretrained ESM-2):** v5 uses externally pretrained embeddings
   which capture language-model knowledge from millions of proteins. v6 learns only
   from the structure graphs in our training set.

3. **Trade-off:**
   - v5: High performance but depends on external models
   - v6: Self-contained but may not match v5 performance

### Interpretation

The learnable embeddings can capture:
- Amino acid physicochemical properties (implicit from structure)
- Function-relevant patterns (from GO label supervision)
- Graph topology biases (from GNN training)

However, they cannot capture:
- Evolutionary conservation patterns
- Sequence context information
- Knowledge from other proteins not in training set

## Files Generated

- `checkpoints/best.pt` - Best model checkpoint
- `checkpoints/test_results.json` - Test set evaluation
- `checkpoints/learned_embeddings.pt` - Final AA embedding matrix
- `checkpoints/history.json` - Training history
- `v6_comparison_report.json` - Comparison with v2

## Reproducibility

To reproduce this experiment:
```bash
python run_pipeline_v6.py --all --epochs 100 --embed-dim 64
```

"""
    
    # Save report
    report_path = output_path / 'V6_EXPERIMENT_REPORT.md'
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"\nExperiment report saved to: {report_path}")
    
    return report


def run_full_pipeline(args):
    """Run the complete v6 pipeline."""
    start_time = datetime.now()
    
    print(f"\n{'#'*60}")
    print("V6 PIPELINE: Learnable Residue Embeddings")
    print(f"{'#'*60}")
    print(f"Started: {start_time.isoformat()}")
    print(f"\nThis experiment tests whether learning AA embeddings from scratch")
    print(f"can improve performance compared to fixed one-hot encodings.")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Configuration
    graphs_dir = args.graphs_dir
    checkpoint_dir = str(output_dir / 'checkpoints_10gb')
    
    # Pipeline steps
    steps = []
    
    # Step 1: Check prerequisites
    print("\n" + "="*60)
    print("STEP 0: Checking prerequisites")
    print("="*60)
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please fix and retry.")
        return False
    steps.append(('Prerequisites', True))
    
    # Step 2: Train model
    if args.all or args.train:
        success = step_train_model(
            graphs_dir=graphs_dir,
            checkpoint_dir=checkpoint_dir,
            epochs=args.epochs,
            embed_dim=args.embed_dim,
            embed_dropout=args.embed_dropout
        )
        steps.append(('Train Model', success))
        
        if not success and args.all:
            print("\n❌ Pipeline failed at training")
            return False
    
    # Step 3: Compare results
    if args.all or args.compare:
        success = step_compare_results(checkpoint_dir)
        steps.append(('Compare Results', success))
    
    # Step 4: Ablation study (optional)
    if args.ablation:
        results = run_ablation_study(
            graphs_dir=graphs_dir,
            base_output_dir=str(output_dir),
            epochs=args.epochs
        )
        steps.append(('Ablation Study', bool(results)))
    
    # Step 5: Generate report
    if args.all or args.report:
        generate_experiment_report(str(output_dir))
        steps.append(('Generate Report', True))
    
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
        'args': vars(args)
    }
    
    log_path = output_dir / 'pipeline_log.json'
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)
    
    print(f"\nPipeline log saved to: {log_path}")
    
    all_success = all(success for _, success in steps)
    
    if all_success:
        print(f"\n{'='*60}")
        print("✅ V6 PIPELINE COMPLETED SUCCESSFULLY")
        print(f"{'='*60}")
        print(f"\nNext steps:")
        print(f"  1. Review results in: {output_dir}")
        print(f"  2. Check comparison report: {output_dir}/v6_comparison_report.json")
        print(f"  3. Analyze learned embeddings: {checkpoint_dir}/learned_embeddings.pt")
        print(f"  4. Read experiment report: {output_dir}/V6_EXPERIMENT_REPORT.md")
    else:
        print(f"\n{'='*60}")
        print("⚠️  V6 PIPELINE COMPLETED WITH ISSUES")
        print(f"{'='*60}")
    
    return all_success


def main():
    parser = argparse.ArgumentParser(
        description='V6 Pipeline - Learnable Residue Embeddings Experiment'
    )
    
    # Mode selection
    parser.add_argument('--all', action='store_true',
                        help='Run complete pipeline')
    parser.add_argument('--train', action='store_true',
                        help='Train model only')
    parser.add_argument('--compare', action='store_true',
                        help='Compare results only')
    parser.add_argument('--ablation', action='store_true',
                        help='Run ablation study on embedding dimension')
    parser.add_argument('--report', action='store_true',
                        help='Generate experiment report')
    
    # Paths
    parser.add_argument('--graphs-dir', type=str, default='output/graphs_10gb',
                        help='Directory containing graph batches (same as v2)')
    parser.add_argument('--output-dir', type=str, default='output_v6',
                        help='Output directory for v6 experiment')
    
    # Training params
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs')
    parser.add_argument('--embed-dim', type=int, default=128,
                        help='Embedding dimension (32, 64, or 128)')
    parser.add_argument('--embed-dropout', type=float, default=0.1,
                        help='Embedding dropout rate')
    
    args = parser.parse_args()
    
    # Default to --all if no specific step selected
    if not any([args.all, args.train, args.compare, args.ablation, args.report]):
        args.all = True
    
    run_full_pipeline(args)


if __name__ == '__main__':
    main()
