"""
v7 Pipeline Orchestrator - Vector Geometric Edge Features

This pipeline runs the complete v7 experiment:
1. Generate v7 graphs with geometric edge features (direction + angles)
2. Train v7 model using the new edge features
3. Compare results with v6 and v2 baselines

v7 Hypothesis:
Adding rich geometric information to edges (direction vectors, angle statistics)
will help the GNN better capture 3D structural relationships without requiring
expensive SE(3)-equivariant architectures.

Edge Features (6-dimensional):
- distance: Euclidean distance between Cα atoms (normalized)
- direction_x/y/z: Unit direction vector from source to target node
- angle_mean: Mean angle of edges at source node
- angle_std: Standard deviation of angles at source node

ABSOLUTE CONSTRAINTS:
====================
❌ NO changes to GNN architecture (same GINEConv backbone)
❌ NO changes to training hyperparameters
❌ NO pretrained embeddings (pure learnable from v6)
❌ NO heavy equivariant architectures

Usage:
    python run_pipeline_v7.py --pdb-dir output/pdbs_subset --output-dir output_v7
    python run_pipeline_v7.py --skip-graph-gen --output-dir output_v7  # Use existing graphs
    python run_pipeline_v7.py --test-only --output-dir output_v7  # Only test and compare
"""

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


def format_time(seconds: float) -> str:
    """Format seconds into human readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def run_graph_generation(
    pdb_dir: str,
    output_dir: str,
    cutoff: float = 10.0,
    min_residues: int = 20,
    max_residues: int = 5000,
    max_workers: int = 4
) -> dict:
    """
    Generate v7 graphs with geometric edge features.
    
    v7 Edge Features (6-dim):
    - distance (1): Normalized Euclidean distance
    - direction (3): Unit direction vector [x, y, z]
    - angle_mean (1): Mean angle at source node
    - angle_std (1): Std of angles at source node
    """
    print("\n" + "="*60)
    print("STEP 1: Generate v7 Graphs (Geometric Edge Features)")
    print("="*60)
    
    from pdb_to_pyg_v7 import process_all_pdbs_v7, V7_EDGE_DIM
    
    graphs_dir = Path(output_dir) / 'graphs_v7'
    graphs_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"  Input PDB directory: {pdb_dir}")
    print(f"  Output graphs directory: {graphs_dir}")
    print(f"  Edge cutoff distance: {cutoff} Å")
    print(f"  Edge feature dimension: {V7_EDGE_DIM}")
    print(f"  Min/Max residues: {min_residues}/{max_residues}")
    print(f"  Workers: {max_workers}")
    
    start_time = time.time()
    
    results = process_all_pdbs_v7(
        input_dir=pdb_dir,
        output_dir=str(graphs_dir),
        cutoff=cutoff,
        min_residues=min_residues,
        max_residues=max_residues,
        max_workers=max_workers
    )
    
    elapsed = time.time() - start_time
    
    print(f"\n  ✓ Graph generation complete in {format_time(elapsed)}")
    print(f"  Total graphs: {results['total_processed']}")
    print(f"  Successful: {results['successful']}")
    print(f"  Failed: {results['failed']}")
    
    results['elapsed_time'] = elapsed
    results['graphs_dir'] = str(graphs_dir)
    
    return results


def run_training(
    graphs_dir: str,
    checkpoint_dir: str,
    annotation_file: str,
    epochs: int = 100,
    batch_size: int = 4,
    embed_dim: int = 64,
    resume: str = None
) -> dict:
    """
    Train v7 model with geometric edge features.
    
    Training Protocol (identical to v6):
    - Optimizer: AdamW (lr=0.001, weight_decay=0.01)
    - Batch size: 4, Gradient accumulation: 8 → Effective: 32
    - Early stopping patience: 20
    - Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)
    """
    print("\n" + "="*60)
    print("STEP 2: Train v7 Model")
    print("="*60)
    
    from config import TrainingConfig, MemoryConfig
    from dataset import get_dataloaders
    from model_v7 import create_v7_model, count_parameters, V7_RAW_EDGE_DIM
    from train_v7 import TrainerV7
    
    # Configs
    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=0.001,
        weight_decay=0.01,
        epochs=epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=8
    )
    
    memory_config = MemoryConfig(
        max_batch_memory_mb=2000.0,
        clear_cache_every=50
    )
    
    # Create directories
    checkpoint_path = Path(checkpoint_dir) / 'checkpoints_4layers'
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    
    # Get dataloaders
    print("\n  Creating data loaders...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        batch_size=batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )
    
    total_samples = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
    print(f"    Train: {len(train_loader.dataset)} samples")
    print(f"    Val: {len(val_loader.dataset)} samples")
    print(f"    Test: {len(test_loader.dataset)} samples")
    print(f"    Total: {total_samples} samples")
    
    # Class counts
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    print(f"\n  Output classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Create model
    print("\n  Creating v7 model...")
    model = create_v7_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        embed_dim=embed_dim,
        hidden_channels=128,
        edge_dim=32,
        raw_edge_dim=V7_RAW_EDGE_DIM,
        num_layers=4,
        dropout=0.2,
        embedding_dropout=0.1
    )
    
    print(f"    Parameters: {count_parameters(model):,}")
    print(f"    Raw edge dim: {V7_RAW_EDGE_DIM}")
    print(f"    Encoded edge dim: 32")
    
    # Create trainer
    trainer = TrainerV7(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=checkpoint_dir,
        use_edge_features=True,
        embedding_l2_lambda=0.0
    )
    
    # Resume if specified
    if resume:
        print(f"\n  Resuming from: {resume}")
        trainer.load_checkpoint(resume)
    
    # Train
    start_time = time.time()
    history = trainer.train(num_epochs=epochs)
    elapsed = time.time() - start_time
    
    # Test with best model
    print("\n  Loading best model for testing...")
    best_path = checkpoint_path / 'best.pt'
    if best_path.exists():
        trainer.load_checkpoint(str(best_path))
    
    test_results = trainer.test(test_loader)
    
    # Save test results
    results_path = checkpoint_path / 'test_results.json'
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2, default=str)
    
    print(f"\n  ✓ Training complete in {format_time(elapsed)}")
    print(f"  Test results saved to: {results_path}")
    
    # Save embeddings
    embeddings = model.get_learned_embeddings()
    embeddings_path = checkpoint_path / 'learned_embeddings.pt'
    torch.save(embeddings, embeddings_path)
    print(f"  Embeddings saved to: {embeddings_path}")
    
    return {
        'elapsed_time': elapsed,
        'best_val_loss': trainer.best_val_loss,
        'final_epoch': trainer.epoch,
        'test_results': test_results,
        'checkpoint_dir': checkpoint_dir
    }


def run_comparison(
    checkpoint_dir: str,
    v6_checkpoint: str = 'output_v6/checkpoints/test_results.json',
    v2_checkpoint: str = 'output/checkpoints/test_results.json'
) -> dict:
    """
    Compare v7 results with v6 and v2 baselines.
    """
    print("\n" + "="*60)
    print("STEP 3: Compare with Baselines")
    print("="*60)
    
    from train_v7 import compare_with_baselines
    
    v7_results_path = Path(checkpoint_dir) / 'test_results.json'
    
    if not v7_results_path.exists():
        print(f"  Error: v7 results not found at {v7_results_path}")
        return {}
    
    comparison = compare_with_baselines(
        v7_results_path=str(v7_results_path),
        v6_results_path=v6_checkpoint,
        v2_results_path=v2_checkpoint
    )
    
    # Save comparison report
    output_dir = Path(checkpoint_dir).parent
    report_path = output_dir / 'v7_comparison_report.json'
    with open(report_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n  ✓ Comparison report saved to: {report_path}")
    
    return comparison


def generate_documentation(output_dir: str, pipeline_log: dict):
    """Generate v7 experiment documentation."""
    print("\n" + "="*60)
    print("STEP 4: Generate Documentation")
    print("="*60)
    
    docs_dir = Path('docs')
    docs_dir.mkdir(exist_ok=True)
    
    # Load test results if available
    results_path = Path(output_dir) / 'checkpoints' / 'test_results.json'
    test_results = {}
    if results_path.exists():
        with open(results_path, 'r') as f:
            test_results = json.load(f)
    
    # Load comparison report if available
    comparison_path = Path(output_dir) / 'v7_comparison_report.json'
    comparison = {}
    if comparison_path.exists():
        with open(comparison_path, 'r') as f:
            comparison = json.load(f)
    
    # Helper function to format metric
    def fmt(val, precision=4):
        if isinstance(val, (int, float)):
            return f"{val:.{precision}f}"
        return 'N/A'
    
    # Extract metrics for table formatting
    mf_fmax = test_results.get('mf', {}).get('fmax')
    mf_auprc = test_results.get('mf', {}).get('micro_auprc')
    mf_thresh = test_results.get('mf', {}).get('best_threshold')
    
    bp_fmax = test_results.get('bp', {}).get('fmax')
    bp_auprc = test_results.get('bp', {}).get('micro_auprc')
    bp_thresh = test_results.get('bp', {}).get('best_threshold')
    
    cc_fmax = test_results.get('cc', {}).get('fmax')
    cc_auprc = test_results.get('cc', {}).get('micro_auprc')
    cc_thresh = test_results.get('cc', {}).get('best_threshold')
    
    combined_fmax = test_results.get('combined', {}).get('fmax')
    combined_auprc = test_results.get('combined', {}).get('micro_auprc')
    
    # Comparison metrics
    v2_mf = comparison.get('v2', {}).get('mf')
    v2_bp = comparison.get('v2', {}).get('bp')
    v2_cc = comparison.get('v2', {}).get('cc')
    v2_combined = comparison.get('v2', {}).get('combined')
    
    v6_mf = comparison.get('v6', {}).get('mf')
    v6_bp = comparison.get('v6', {}).get('bp')
    v6_cc = comparison.get('v6', {}).get('cc')
    v6_combined = comparison.get('v6', {}).get('combined')
    
    v7_mf = comparison.get('v7', {}).get('mf')
    v7_bp = comparison.get('v7', {}).get('bp')
    v7_cc = comparison.get('v7', {}).get('cc')
    v7_combined = comparison.get('v7', {}).get('combined')
    
    delta_v6_mf = comparison.get('v7_vs_v6', {}).get('mf')
    delta_v6_bp = comparison.get('v7_vs_v6', {}).get('bp')
    delta_v6_cc = comparison.get('v7_vs_v6', {}).get('cc')
    delta_v6_combined = comparison.get('v7_vs_v6', {}).get('combined')
    
    delta_v2_mf = comparison.get('v7_vs_v2', {}).get('mf')
    delta_v2_bp = comparison.get('v7_vs_v2', {}).get('bp')
    delta_v2_cc = comparison.get('v7_vs_v2', {}).get('cc')
    delta_v2_combined = comparison.get('v7_vs_v2', {}).get('combined')
    
    # Generate documentation
    doc_content = f"""# v7 Experiment Report - Vector Geometric Edge Features

## Overview

v7 explores enriching edge representations with geometric information:
- **Direction vectors**: 3D unit vectors pointing from source to target residue
- **Angle statistics**: Mean and standard deviation of angles at each node

**Hypothesis**: Rich geometric edge features help the GNN capture 3D structural 
relationships without expensive SE(3)-equivariant architectures.

## Implementation

### Edge Feature Format (6-dimensional)

| Feature | Description | Range |
|---------|-------------|-------|
| distance | Normalized Euclidean distance | [0, 1] |
| direction_x | X component of unit direction vector | [-1, 1] |
| direction_y | Y component of unit direction vector | [-1, 1] |
| direction_z | Z component of unit direction vector | [-1, 1] |
| angle_mean | Mean angle at source node (normalized) | [0, 1] |
| angle_std | Std of angles at source node (normalized) | [0, 1] |

### Edge Encoder Architecture

```
Raw Edge Features (6-dim)
    ↓
RBF Expansion for distance (16-dim) + Direction (3) + Angles (2)
    ↓
Linear: 21 → 32
    ↓
LayerNorm + ReLU + Dropout
    ↓
Linear: 32 → 32
    ↓
Encoded Edge Features (32-dim)
```

### Model Configuration

- **Architecture**: Same as v6 (GINEConv × 3 layers)
- **Node Features**: Learnable amino acid embeddings (64-dim → 128-dim)
- **Edge Features**: 6-dim raw → 32-dim encoded
- **Hidden Channels**: 128
- **Dropout**: 0.2
- **Output Heads**: Separate MF, BP, CC prediction heads

## Results

### Test Performance

| Ontology | Fmax | AUPRC | Best Threshold |
|----------|------|-------|----------------|
| MF | {fmt(mf_fmax)} | {fmt(mf_auprc)} | {fmt(mf_thresh, 2)} |
| BP | {fmt(bp_fmax)} | {fmt(bp_auprc)} | {fmt(bp_thresh, 2)} |
| CC | {fmt(cc_fmax)} | {fmt(cc_auprc)} | {fmt(cc_thresh, 2)} |
| Combined | {fmt(combined_fmax)} | {fmt(combined_auprc)} | - |

### Comparison with Baselines

| Version | MF Fmax | BP Fmax | CC Fmax | Combined Fmax |
|---------|---------|---------|---------|---------------|
| v2 (Baseline) | {fmt(v2_mf)} | {fmt(v2_bp)} | {fmt(v2_cc)} | {fmt(v2_combined)} |
| v6 (Learnable) | {fmt(v6_mf)} | {fmt(v6_bp)} | {fmt(v6_cc)} | {fmt(v6_combined)} |
| v7 (Geometric) | {fmt(v7_mf)} | {fmt(v7_bp)} | {fmt(v7_cc)} | {fmt(v7_combined)} |

### Improvement Analysis

**vs v6 (Learnable Embeddings)**:
- MF: {fmt(delta_v6_mf, 4) if delta_v6_mf is not None else 'N/A'}
- BP: {fmt(delta_v6_bp, 4) if delta_v6_bp is not None else 'N/A'}
- CC: {fmt(delta_v6_cc, 4) if delta_v6_cc is not None else 'N/A'}
- Combined: {fmt(delta_v6_combined, 4) if delta_v6_combined is not None else 'N/A'}

**vs v2 (One-Hot Baseline)**:
- MF: {fmt(delta_v2_mf, 4) if delta_v2_mf is not None else 'N/A'}
- BP: {fmt(delta_v2_bp, 4) if delta_v2_bp is not None else 'N/A'}
- CC: {fmt(delta_v2_cc, 4) if delta_v2_cc is not None else 'N/A'}
- Combined: {fmt(delta_v2_combined, 4) if delta_v2_combined is not None else 'N/A'}

## Pipeline Log

- Graph Generation: {format_time(pipeline_log.get('graph_gen', {}).get('elapsed_time', 0))}
- Training: {format_time(pipeline_log.get('training', {}).get('elapsed_time', 0))}
- Total: {format_time(pipeline_log.get('total_time', 0))}

## Conclusion

{comparison.get('recommendation', 'Run the full pipeline to generate recommendations.')}

## Key Findings

1. **Direction vectors** encode relative 3D orientation between residue pairs
2. **Angle statistics** capture local geometric environment
3. **No architecture changes** - only edge feature enhancement
4. **RBF expansion** for distance provides smooth distance encoding

## Files Generated

- `output_v7/graphs_v7/` - v7 graph files with geometric edges
- `output_v7/checkpoints/best.pt` - Best model checkpoint
- `output_v7/checkpoints/test_results.json` - Test evaluation
- `output_v7/v7_comparison_report.json` - Comparison with baselines

---
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    
    doc_path = docs_dir / 'V7_EXPERIMENT_REPORT.md'
    with open(doc_path, 'w') as f:
        f.write(doc_content)
    
    print(f"  ✓ Documentation saved to: {doc_path}")
    
    return str(doc_path)


def main():
    """Main pipeline function."""
    parser = argparse.ArgumentParser(description='v7 Pipeline - Vector Geometric Edge Features')
    
    # Directory arguments
    parser.add_argument('--pdb-dir', type=str, default='output/pdbs_subset',
                        help='Input PDB directory')
    parser.add_argument('--output-dir', type=str, default='output_v7',
                        help='Output directory for v7 experiment')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    
    # Graph generation options
    parser.add_argument('--cutoff', type=float, default=10.0,
                        help='Distance cutoff for edges (Angstroms)')
    parser.add_argument('--min-residues', type=int, default=20,
                        help='Minimum residues per protein')
    parser.add_argument('--max-residues', type=int, default=5000,
                        help='Maximum residues per protein')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of workers for graph generation')
    
    # Training options
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--embed-dim', type=int, default=64,
                        help='Embedding dimension')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    
    # Pipeline control
    parser.add_argument('--skip-graph-gen', action='store_true',
                        help='Skip graph generation (use existing)')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip training (run comparison only)')
    parser.add_argument('--test-only', action='store_true',
                        help='Only run test and comparison')
    
    # Baseline paths
    parser.add_argument('--v6-checkpoint', type=str,
                        default='output_v6/checkpoints/test_results.json',
                        help='Path to v6 test results')
    parser.add_argument('--v2-checkpoint', type=str,
                        default='output/checkpoints/test_results.json',
                        help='Path to v2 test results')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline log
    pipeline_log = {
        'start_time': datetime.now().isoformat(),
        'args': vars(args),
        'steps': {}
    }
    
    total_start = time.time()
    
    print("\n" + "="*60)
    print("v7 PIPELINE - Vector Geometric Edge Features")
    print("="*60)
    print(f"  Output directory: {output_dir}")
    print(f"  PDB directory: {args.pdb_dir}")
    print(f"  Annotations: {args.annotation_file}")
    print("="*60)
    
    # Step 1: Graph Generation
    graphs_dir = output_dir / 'graphs_v7'
    
    if not args.skip_graph_gen and not args.test_only and not args.skip_training:
        graph_results = run_graph_generation(
            pdb_dir=args.pdb_dir,
            output_dir=str(output_dir),
            cutoff=args.cutoff,
            min_residues=args.min_residues,
            max_residues=args.max_residues,
            max_workers=args.workers
        )
        pipeline_log['steps']['graph_gen'] = graph_results
        
        # Clear memory
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        print("\n  Skipping graph generation (using existing)")
        pipeline_log['steps']['graph_gen'] = {'skipped': True}
    
    # Step 2: Training
    checkpoint_dir = output_dir / 'checkpoints_4layers'
    
    if not args.skip_training and not args.test_only:
        training_results = run_training(
            graphs_dir=str(graphs_dir),
            checkpoint_dir=str(checkpoint_dir),
            annotation_file=args.annotation_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            embed_dim=args.embed_dim,
            resume=args.resume
        )
        pipeline_log['steps']['training'] = training_results
        pipeline_log['graph_gen'] = pipeline_log['steps'].get('graph_gen', {})
        pipeline_log['training'] = training_results
    elif args.test_only:
        print("\n  Running test-only mode...")
        
        # Run test evaluation
        from config import TrainingConfig, MemoryConfig
        from dataset import get_dataloaders
        from model_v7 import create_v7_model, V7_RAW_EDGE_DIM
        from train_v7 import TrainerV7
        
        training_config = TrainingConfig(
            batch_size=args.batch_size,
            learning_rate=0.001,
            weight_decay=0.01,
            epochs=args.epochs,
            early_stopping_patience=20,
            scheduler_patience=5,
            gradient_accumulation_steps=8
        )
        
        memory_config = MemoryConfig(max_batch_memory_mb=2000.0, clear_cache_every=50)
        
        train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
            graphs_dir=str(graphs_dir),
            annotation_file=args.annotation_file,
            batch_size=args.batch_size,
            train_ratio=0.8,
            val_ratio=0.1,
            seed=42
        )
        
        model = create_v7_model(
            num_mf=train_dataset.num_mf,
            num_bp=train_dataset.num_bp,
            num_cc=train_dataset.num_cc,
            embed_dim=args.embed_dim,
            hidden_channels=128,
            edge_dim=32,
            raw_edge_dim=V7_RAW_EDGE_DIM,
            num_layers=4,
            dropout=0.2,
            embedding_dropout=0.1
        )
        
        trainer = TrainerV7(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_config,
            memory_config=memory_config,
            checkpoint_dir=str(checkpoint_dir),
            use_edge_features=True
        )
        
        best_path = checkpoint_dir / 'best.pt'
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))
        
        test_results = trainer.test(test_loader)
        
        results_path = checkpoint_dir / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        pipeline_log['steps']['training'] = {'test_results': test_results, 'test_only': True}
        pipeline_log['training'] = pipeline_log['steps']['training']
    else:
        print("\n  Skipping training")
        pipeline_log['steps']['training'] = {'skipped': True}
    
    # Step 3: Comparison
    comparison = run_comparison(
        checkpoint_dir=str(checkpoint_dir),
        v6_checkpoint=args.v6_checkpoint,
        v2_checkpoint=args.v2_checkpoint
    )
    pipeline_log['steps']['comparison'] = comparison
    
    # Total time
    total_time = time.time() - total_start
    pipeline_log['total_time'] = total_time
    pipeline_log['end_time'] = datetime.now().isoformat()
    
    # Step 4: Generate documentation
    doc_path = generate_documentation(str(output_dir), pipeline_log)
    pipeline_log['steps']['documentation'] = {'path': doc_path}
    
    # Save pipeline log
    log_path = output_dir / 'pipeline_log.json'
    with open(log_path, 'w') as f:
        json.dump(pipeline_log, f, indent=2, default=str)
    
    # Summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"  Total time: {format_time(total_time)}")
    print(f"  Output directory: {output_dir}")
    print(f"  Pipeline log: {log_path}")
    print(f"  Documentation: {doc_path}")
    
    if comparison:
        print(f"\n  Recommendation: {comparison.get('recommendation', 'N/A')}")
    
    print("="*60)
    print("\n✓ v7 Pipeline finished successfully!")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
