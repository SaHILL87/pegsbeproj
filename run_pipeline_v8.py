"""
v8 Pipeline Orchestrator - Controlled GAT Ablation

This pipeline runs the v8 experiment:
1. Use existing v7 graphs with geometric edge features
2. Train v8 model (hybrid GINE-GAT-GINE architecture)
3. Compare results with v7, v6, and v2 baselines

v8 Hypothesis:
Testing whether attention-based message passing (GAT) provides any additional
benefit on top of explicit geometric edge features from v7.

THIS IS A CONTROLLED ABLATION - NOT A NEW ARCHITECTURE.

SINGLE MODIFICATION FROM v7:
- Replace ONLY the middle layer with GATConv
- Layer 1: GINEConv (geometry-driven)
- Layer 2: GATConv (attention-based)  ← ONLY CHANGE
- Layer 3: GINEConv (geometry-driven)

ABSOLUTE CONSTRAINTS:
====================
❌ NO graph construction changes (uses v7 graphs)
❌ NO geometry feature removal
❌ NO depth increase (still 3 layers)
❌ NO transformers or hierarchical models
❌ NO hyperparameter tuning
❌ NO edge-conditioned attention in GAT

Usage:
    python run_pipeline_v8.py --output-dir output_v8  # Full pipeline
    python run_pipeline_v8.py --output-dir output_v8 --graphs-dir output_v7/graphs_v7
    python run_pipeline_v8.py --test-only --output-dir output_v8  # Only test and compare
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
    Train v8 model with hybrid GINE-GAT-GINE architecture.
    
    Training Protocol (IDENTICAL to v7):
    - Optimizer: AdamW (lr=0.001, weight_decay=0.01)
    - Batch size: 4, Gradient accumulation: 8 → Effective: 32
    - Early stopping patience: 20
    - Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)
    
    Architecture (v8 MODIFICATION):
    - Layer 1: GINEConv (geometry-driven)
    - Layer 2: GATConv (4 heads, attention-based)  ← ONLY CHANGE
    - Layer 3: GINEConv (geometry-driven)
    """
    print("\n" + "="*60)
    print("STEP 1: Train v8 Model (Controlled GAT Ablation)")
    print("="*60)
    
    from config import TrainingConfig, MemoryConfig
    from dataset import get_dataloaders
    from model_v8 import (
        create_v8_model, count_parameters, 
        V8_RAW_EDGE_DIM, V8_GAT_HEADS
    )
    from train_v8 import TrainerV8
    
    # Configs (IDENTICAL to v7)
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
    checkpoint_path = Path(checkpoint_dir)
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
    
    # Create v8 model
    print("\n  Creating v8 model (GINE-GAT-GINE hybrid)...")
    model = create_v8_model(
        num_mf=num_mf,
        num_bp=num_bp,
        num_cc=num_cc,
        embed_dim=embed_dim,
        hidden_channels=128,
        edge_dim=32,
        raw_edge_dim=V8_RAW_EDGE_DIM,
        dropout=0.2,
        embedding_dropout=0.1,
        gat_heads=V8_GAT_HEADS
    )
    
    print(f"    Parameters: {count_parameters(model):,}")
    print(f"    Raw edge dim: {V8_RAW_EDGE_DIM}")
    print(f"    Encoded edge dim: 32")
    print(f"    GAT heads: {V8_GAT_HEADS}")
    
    # Create trainer
    trainer = TrainerV8(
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
    v7_checkpoint: str = 'output_v7/checkpoints/test_results.json',
    v6_checkpoint: str = 'output_v6/checkpoints/test_results.json',
    v2_checkpoint: str = 'output/checkpoints/test_results.json'
) -> dict:
    """
    Compare v8 results with v7, v6, and v2 baselines.
    """
    print("\n" + "="*60)
    print("STEP 2: Compare with Baselines")
    print("="*60)
    
    from train_v8 import compare_with_baselines
    
    v8_results_path = Path(checkpoint_dir) / 'test_results.json'
    
    if not v8_results_path.exists():
        print(f"  Error: v8 results not found at {v8_results_path}")
        return {}
    
    comparison = compare_with_baselines(
        v8_results_path=str(v8_results_path),
        v7_results_path=v7_checkpoint,
        v6_results_path=v6_checkpoint,
        v2_results_path=v2_checkpoint
    )
    
    # Save comparison report
    output_dir = Path(checkpoint_dir).parent
    report_path = output_dir / 'v8_comparison_report.json'
    with open(report_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n  ✓ Comparison report saved to: {report_path}")
    
    return comparison


def generate_documentation(output_dir: str, pipeline_log: dict):
    """Generate v8 experiment documentation."""
    print("\n" + "="*60)
    print("STEP 3: Generate Documentation")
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
    comparison_path = Path(output_dir) / 'v8_comparison_report.json'
    comparison = {}
    if comparison_path.exists():
        with open(comparison_path, 'r') as f:
            comparison = json.load(f)
    
    # Helper function to format metric
    def fmt(val, precision=4):
        if isinstance(val, (int, float)):
            return f"{val:.{precision}f}"
        return 'N/A'
    
    # Extract metrics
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
    v7_mf = comparison.get('v7', {}).get('mf')
    v7_bp = comparison.get('v7', {}).get('bp')
    v7_cc = comparison.get('v7', {}).get('cc')
    v7_combined = comparison.get('v7', {}).get('combined')
    
    v8_mf = comparison.get('v8', {}).get('mf')
    v8_bp = comparison.get('v8', {}).get('bp')
    v8_cc = comparison.get('v8', {}).get('cc')
    v8_combined = comparison.get('v8', {}).get('combined')
    
    delta_v7_mf = comparison.get('v8_vs_v7', {}).get('mf')
    delta_v7_bp = comparison.get('v8_vs_v7', {}).get('bp')
    delta_v7_cc = comparison.get('v8_vs_v7', {}).get('cc')
    delta_v7_combined = comparison.get('v8_vs_v7', {}).get('combined')
    
    # Generate documentation
    doc_content = f"""# v8 Experiment Report - Controlled GAT Ablation

## Overview

v8 is a **controlled ablation study** testing whether attention-based message passing 
provides additional benefit on top of explicit geometric edge features from v7.

**Hypothesis**: Learned attention in the middle layer may help reweight neighbor 
contributions beyond what explicit geometric features provide.

## Single Modification

The ONLY change from v7:
- **Layer 2**: GINEConv → GATConv

```
v7:  GINEConv → GINEConv → GINEConv
v8:  GINEConv → GATConv  → GINEConv  ← HYBRID
```

## Implementation

### Hybrid Architecture

| Layer | Type | Features Used | Purpose |
|-------|------|---------------|---------|
| 1 | GINEConv | Geometric edges (6-dim) | Geometry-driven aggregation |
| 2 | GATConv | None (attention only) | Learned reweighting |
| 3 | GINEConv | Geometric edges (6-dim) | Geometry-driven aggregation |

### GAT Configuration (STRICT)

| Parameter | Value | Constraint |
|-----------|-------|------------|
| Heads | 4 | Fixed |
| Output per head | 32 | 4 × 32 = 128 total |
| Attention type | Standard | NO edge-aware attention |
| Dropout | 0.2 | Same as v7 |

### Edge Features (from v7 graphs)

| Feature | Description | Range |
|---------|-------------|-------|
| distance | Normalized Euclidean distance | [0, 1] |
| direction_x | X component of unit direction vector | [-1, 1] |
| direction_y | Y component of unit direction vector | [-1, 1] |
| direction_z | Z component of unit direction vector | [-1, 1] |
| angle_mean | Mean angle at source node | [0, 1] |
| angle_std | Std of angles at source node | [0, 1] |

## Results

### Test Performance

| Ontology | Fmax | AUPRC | Best Threshold |
|----------|------|-------|----------------|
| MF | {fmt(mf_fmax)} | {fmt(mf_auprc)} | {fmt(mf_thresh, 2)} |
| BP | {fmt(bp_fmax)} | {fmt(bp_auprc)} | {fmt(bp_thresh, 2)} |
| CC | {fmt(cc_fmax)} | {fmt(cc_auprc)} | {fmt(cc_thresh, 2)} |
| Combined | {fmt(combined_fmax)} | {fmt(combined_auprc)} | - |

### Comparison with v7 (Primary Baseline)

| Metric | v7 (Geometry) | v8 (GAT Ablation) | Δ |
|--------|---------------|-------------------|---|
| MF Fmax | {fmt(v7_mf)} | {fmt(v8_mf)} | {fmt(delta_v7_mf) if delta_v7_mf is not None else 'N/A'} |
| BP Fmax | {fmt(v7_bp)} | {fmt(v8_bp)} | {fmt(delta_v7_bp) if delta_v7_bp is not None else 'N/A'} |
| CC Fmax | {fmt(v7_cc)} | {fmt(v8_cc)} | {fmt(delta_v7_cc) if delta_v7_cc is not None else 'N/A'} |
| Combined | {fmt(v7_combined)} | {fmt(v8_combined)} | {fmt(delta_v7_combined) if delta_v7_combined is not None else 'N/A'} |

## Ablation Analysis

### What We're Testing

1. **Geometry alone (v7)**: GINEConv uses explicit geometric edge features
2. **Geometry + Attention (v8)**: Can learned attention improve upon explicit geometry?

### Expected Outcomes

| Outcome | Interpretation |
|---------|----------------|
| v8 > v7 | Attention provides complementary information |
| v8 ≈ v7 | Attention is redundant with geometric features |
| v8 < v7 | Attention disrupts geometric aggregation |

## Pipeline Log

- Training: {format_time(pipeline_log.get('training', {}).get('elapsed_time', 0))}
- Total: {format_time(pipeline_log.get('total_time', 0))}

## Conclusion

{comparison.get('recommendation', 'Run the full pipeline to generate recommendations.')}

## Key Findings

1. **Single modification**: Only middle layer changed (GINEConv → GATConv)
2. **Same geometric features**: v8 uses identical edge features as v7
3. **Controlled ablation**: Tests attention contribution in isolation
4. **No hyperparameter tuning**: Fair comparison with v7

## Files Generated

- `output_v8/checkpoints/best.pt` - Best model checkpoint
- `output_v8/checkpoints/test_results.json` - Test evaluation
- `output_v8/v8_comparison_report.json` - Comparison with baselines

---
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    
    doc_path = docs_dir / 'V8_EXPERIMENT_REPORT.md'
    with open(doc_path, 'w') as f:
        f.write(doc_content)
    
    print(f"  ✓ Documentation saved to: {doc_path}")
    
    return str(doc_path)


def main():
    """Main pipeline function."""
    parser = argparse.ArgumentParser(description='v8 Pipeline - Controlled GAT Ablation')
    
    # Directory arguments
    parser.add_argument('--graphs-dir', type=str, default='output_v7/graphs_v7',
                        help='Input graphs directory (uses v7 graphs)')
    parser.add_argument('--output-dir', type=str, default='output_v8',
                        help='Output directory for v8 experiment')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    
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
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip training (run comparison only)')
    parser.add_argument('--test-only', action='store_true',
                        help='Only run test and comparison')
    
    # Baseline paths
    parser.add_argument('--v7-checkpoint', type=str,
                        default='output_v7/checkpoints/test_results.json',
                        help='Path to v7 test results')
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
    
    # Create subdirectories
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    # Initialize pipeline log
    pipeline_log = {
        'start_time': datetime.now().isoformat(),
        'args': vars(args),
        'steps': {}
    }
    
    total_start = time.time()
    
    print("\n" + "="*60)
    print("v8 PIPELINE - Controlled GAT Ablation")
    print("="*60)
    print(f"  Output directory: {output_dir}")
    print(f"  Graphs directory: {args.graphs_dir}")
    print(f"  Annotations: {args.annotation_file}")
    print()
    print("  Architecture: GINE → GAT → GINE (hybrid)")
    print("  Single modification: Middle layer GINEConv → GATConv")
    print("="*60)
    
    # Step 1: Training
    checkpoint_dir = output_dir / 'checkpoints'
    
    if not args.skip_training and not args.test_only:
        training_results = run_training(
            graphs_dir=args.graphs_dir,
            checkpoint_dir=str(checkpoint_dir),
            annotation_file=args.annotation_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            embed_dim=args.embed_dim,
            resume=args.resume
        )
        pipeline_log['steps']['training'] = training_results
        pipeline_log['training'] = training_results
    elif args.test_only:
        print("\n  Running test-only mode...")
        
        from config import TrainingConfig, MemoryConfig
        from dataset import get_dataloaders
        from model_v8 import create_v8_model, V8_RAW_EDGE_DIM, V8_GAT_HEADS
        from train_v8 import TrainerV8
        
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
            graphs_dir=args.graphs_dir,
            annotation_file=args.annotation_file,
            batch_size=args.batch_size,
            train_ratio=0.8,
            val_ratio=0.1,
            seed=42
        )
        
        model = create_v8_model(
            num_mf=train_dataset.num_mf,
            num_bp=train_dataset.num_bp,
            num_cc=train_dataset.num_cc,
            embed_dim=args.embed_dim,
            hidden_channels=128,
            edge_dim=32,
            raw_edge_dim=V8_RAW_EDGE_DIM,
            dropout=0.2,
            embedding_dropout=0.1,
            gat_heads=V8_GAT_HEADS
        )
        
        trainer = TrainerV8(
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
    
    # Step 2: Comparison
    comparison = run_comparison(
        checkpoint_dir=str(checkpoint_dir),
        v7_checkpoint=args.v7_checkpoint,
        v6_checkpoint=args.v6_checkpoint,
        v2_checkpoint=args.v2_checkpoint
    )
    pipeline_log['steps']['comparison'] = comparison
    
    # Total time
    total_time = time.time() - total_start
    pipeline_log['total_time'] = total_time
    pipeline_log['end_time'] = datetime.now().isoformat()
    
    # Step 3: Generate documentation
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
        avg_delta = comparison.get('avg_delta_vs_v7', 0)
        print(f"  Avg Fmax delta vs v7: {avg_delta:+.4f}")
    
    print("="*60)
    print("\n✓ v8 Pipeline finished successfully!")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
