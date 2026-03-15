"""
v9 Pipeline Orchestrator

Runs the complete v9 experiment:
1. Generate v9 graphs with rich node features (40-dim) and edge features (5-dim)
2. Train v9 model (dual-conv + label embeddings)
3. Evaluate and compare with baselines

Usage:
    python run_pipeline_v9.py --pdb-dir pdbs --output-dir output_v9
    python run_pipeline_v9.py --pdb-dir pdbs --output-dir output_v9 --resume
    python run_pipeline_v9.py --skip-graph-gen --output-dir output_v9 --graphs-dir output_v9/graphs_v9
    python run_pipeline_v9.py --train-only --output-dir output_v9 --graphs-dir output_v9/graphs_v9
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
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


# =========================================================================
# STEP 1: Graph Generation
# =========================================================================

def run_graph_generation(
    pdb_dir: str,
    output_dir: str,
    threshold: float = 10.0,
    max_neighbors: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 5000,
    batch_size: int = 100,
    workers: int = 4,
    resume: bool = False
) -> dict:
    """Generate v9 graphs from PDB files."""
    print("\n" + "=" * 60)
    print("STEP 1: Generate v9 Graphs (40-dim nodes, 5-dim edges)")
    print("=" * 60)

    from pdb_to_pyg_v9 import V9_NODE_DIM, V9_EDGE_DIM

    graphs_dir = Path(output_dir) / "graphs_v9"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print(f"  PDB directory:  {pdb_dir}")
    print(f"  Output graphs:  {graphs_dir}")
    print(f"  Threshold:      {threshold} A")
    print(f"  Max neighbors:  {max_neighbors}")
    print(f"  Node dim:       {V9_NODE_DIM}")
    print(f"  Edge dim:       {V9_EDGE_DIM}")
    print(f"  Workers:        {workers}")

    # Build argument namespace expected by pdb_to_pyg_v9.process_pdb
    # Must use argparse.Namespace (not a local class) so it's picklable for ProcessPoolExecutor
    import argparse as _ap
    args = _ap.Namespace(
        pdb_dir=pdb_dir,
        output_dir=str(graphs_dir),
        threshold=threshold,
        max_neighbors=max_neighbors,
        min_nodes=min_nodes,
        max_nodes=max_nodes,
        batch_size=batch_size,
        workers=workers,
        resume=resume,
    )

    start_time = time.time()

    # Use the v9 builder functions directly
    from pdb_to_pyg_v9 import (
        process_pdb,
        recover_processed_from_batches,
    )
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tqdm import tqdm

    pdb_path = Path(pdb_dir)
    pdb_files = sorted(
        list(pdb_path.glob("*.pdb")) + list(pdb_path.glob("*.cif"))
    )
    print(f"  Total PDB/CIF files found: {len(pdb_files)}")

    processed_graphs, processed_pdbs, batch_num = set(), set(), 0
    if resume:
        processed_graphs, processed_pdbs, batch_num = recover_processed_from_batches(graphs_dir)

    remaining = [p for p in pdb_files if p.stem.upper() not in processed_pdbs]
    print(f"  Remaining to process: {len(remaining)}")

    all_graphs = []
    total_new = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_pdb, str(p), args): p for p in remaining}

        with tqdm(total=len(futures), desc="Building v9 graphs") as pbar:
            for fut in as_completed(futures):
                try:
                    graphs = fut.result()
                    for g in graphs:
                        if g.graph_id in processed_graphs:
                            continue
                        all_graphs.append(g)
                        processed_graphs.add(g.graph_id)
                        total_new += 1

                        if len(all_graphs) >= batch_size:
                            out = graphs_dir / f"graphs_batch_{batch_num:04d}.pt"
                            torch.save(all_graphs, out)
                            batch_num += 1
                            all_graphs = []
                except Exception as e:
                    failed += 1
                    if failed <= 5:
                        print(f"\n  [ERROR] {futures[fut].name}: {e}")
                pbar.update(1)

    if all_graphs:
        out = graphs_dir / f"graphs_batch_{batch_num:04d}.pt"
        torch.save(all_graphs, out)
        batch_num += 1

    elapsed = time.time() - start_time

    print(f"\n  Graph generation complete in {format_time(elapsed)}")
    print(f"  New graphs: {total_new}")
    print(f"  Total graphs: {len(processed_graphs)}")
    print(f"  Batch files: {batch_num}")
    print(f"  Failed: {failed}")

    gc.collect()

    return {
        "graphs_dir": str(graphs_dir),
        "total_graphs": len(processed_graphs),
        "batch_files": batch_num,
        "failed": failed,
        "elapsed_time": elapsed,
    }


# =========================================================================
# STEP 2: Training
# =========================================================================

def run_training(
    graphs_dir: str,
    output_dir: str,
    annotation_file: str,
    epochs: int = 100,
    vram_gb: float = 8.0,
    batch_size: int = None,
    accum_steps: int = None,
    lr: float = 5e-4,
    resume: str = None,
    use_label_embed: bool = True,
    use_cooc_reg: bool = True,
    use_amp: bool = True,
) -> dict:
    """Train v9 model."""
    print("\n" + "=" * 60)
    print("STEP 2: Train v9 Model")
    print("=" * 60)

    from dataset import get_dataloaders
    from model_v9 import create_v9_model, count_parameters, V9_NODE_DIM, V9_EDGE_DIM
    from train_v9 import TrainerV9, build_cooccurrence_embeddings

    # VRAM-based defaults
    if batch_size is None:
        batch_size = 16 if vram_gb >= 8.0 else (8 if vram_gb >= 6.0 else 4)
    if accum_steps is None:
        accum_steps = 2 if vram_gb >= 8.0 else (4 if vram_gb >= 6.0 else 8)

    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Graphs dir:       {graphs_dir}")
    print(f"  Checkpoint dir:   {checkpoint_dir}")
    print(f"  VRAM:             {vram_gb} GB")
    print(f"  Batch size:       {batch_size}")
    print(f"  Accum steps:      {accum_steps}")
    print(f"  Effective batch:  {batch_size * accum_steps}")
    print(f"  Learning rate:    {lr}")
    print(f"  Label embed:      {use_label_embed}")
    print(f"  Cooc regularizer: {use_cooc_reg}")
    print(f"  AMP:              {use_amp}")

    # Dataloaders
    print("\n  Creating data loaders...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        batch_size=batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
    )

    print(f"    Train: {len(train_loader.dataset)}")
    print(f"    Val:   {len(val_loader.dataset)}")
    print(f"    Test:  {len(test_loader.dataset)}")

    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    print(f"    Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")

    # Co-occurrence embeddings
    init_mf = init_bp = init_cc = None
    if use_label_embed:
        print("\n  Building co-occurrence label embeddings (SVD)...")
        try:
            init_mf, init_bp, init_cc = build_cooccurrence_embeddings(
                train_loader, num_mf, num_bp, num_cc,
                emb_dim=192 if vram_gb >= 8.0 else 128
            )
            print("    Co-occurrence embeddings ready")
        except Exception as e:
            print(f"    [WARN] Could not build co-occurrence embeddings: {e}")
            print("    Falling back to random initialization")

    # Model
    print("\n  Creating v9 model...")
    model = create_v9_model(
        n_mf=num_mf,
        n_bp=num_bp,
        n_cc=num_cc,
        vram_gb=vram_gb,
        use_label_embed=use_label_embed,
        init_embeddings_mf=init_mf,
        init_embeddings_bp=init_bp,
        init_embeddings_cc=init_cc,
    )
    print(f"    Parameters: {count_parameters(model):,}")

    # Training config
    from config import TrainingConfig, MemoryConfig

    training_config = TrainingConfig(
        batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        epochs=epochs,
        early_stopping_patience=20,
        scheduler_patience=5,
        gradient_accumulation_steps=accum_steps,
    )

    memory_config = MemoryConfig(
        max_batch_memory_mb=4000.0 if vram_gb >= 8.0 else 2000.0,
        clear_cache_every=50,
    )

    # Trainer
    trainer = TrainerV9(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=str(checkpoint_dir),
        use_cooc_reg=use_cooc_reg,
        use_amp=use_amp,
    )

    if resume:
        print(f"\n  Resuming from: {resume}")
        trainer.load_checkpoint(resume)

    # Train
    start_time = time.time()
    history = trainer.train(num_epochs=epochs)
    elapsed = time.time() - start_time

    # Test with best model
    print("\n  Loading best model for testing...")
    best_path = checkpoint_dir / "best.pt"
    if best_path.exists():
        trainer.load_checkpoint(str(best_path))

    test_results = trainer.test(test_loader)

    # Save
    results_path = checkpoint_dir / "test_results.json"
    with open(results_path, "w") as f:
        json.dump(test_results, f, indent=2, default=str)

    print(f"\n  Training complete in {format_time(elapsed)}")
    print(f"  Test results saved to: {results_path}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "elapsed_time": elapsed,
        "best_val_loss": getattr(trainer, "best_val_loss", None),
        "test_results": test_results,
    }


# =========================================================================
# STEP 3: Compare
# =========================================================================

def run_comparison(output_dir: str) -> dict:
    """Compare v9 with prior versions."""
    print("\n" + "=" * 60)
    print("STEP 3: Compare with Baselines")
    print("=" * 60)

    v9_path = Path(output_dir) / "checkpoints" / "test_results.json"
    baselines = {
        "v2": Path("output") / "checkpoints" / "test_results.json",
        "v7": Path("output_v7") / "checkpoints" / "test_results.json",
        "v8": Path("output_v8") / "checkpoints" / "test_results.json",
    }

    if not v9_path.exists():
        print("  v9 results not found, skipping comparison")
        return {}

    with open(v9_path) as f:
        v9 = json.load(f)

    comparison = {"v9": v9}

    for name, path in baselines.items():
        if path.exists():
            with open(path) as f:
                comparison[name] = json.load(f)
            print(f"  Loaded {name} results from {path}")
        else:
            print(f"  {name} results not found at {path}")

    # Print comparison table
    print("\n  --- Fmax Comparison ---")
    header = f"  {'Version':<8} {'MF':>8} {'BP':>8} {'CC':>8}"
    print(header)
    print("  " + "-" * 36)

    for ver in ["v2", "v7", "v8", "v9"]:
        if ver in comparison:
            res = comparison[ver]
            mf = res.get("mf", {}).get("fmax", "N/A")
            bp = res.get("bp", {}).get("fmax", "N/A")
            cc = res.get("cc", {}).get("fmax", "N/A")

            def fmt(v):
                return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)

            print(f"  {ver:<8} {fmt(mf):>8} {fmt(bp):>8} {fmt(cc):>8}")

    report_path = Path(output_dir) / "v9_comparison.json"
    with open(report_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\n  Comparison saved to: {report_path}")

    return comparison


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="v9 Pipeline Orchestrator")
    parser.add_argument("--pdb-dir", type=str, default="pdbs",
                        help="Directory with PDB/CIF files")
    parser.add_argument("--output-dir", type=str, default="output_v9",
                        help="Output directory for all v9 artifacts")
    parser.add_argument("--graphs-dir", type=str, default=None,
                        help="Use pre-built graphs (skip graph generation)")
    parser.add_argument("--annotation-file", type=str,
                        default="annotations/nrPDB-GO_2019.06.18_annot.tsv")

    # Graph generation options
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--max-neighbors", type=int, default=20)
    parser.add_argument("--graph-batch-size", type=int, default=100)
    parser.add_argument("--graph-workers", type=int, default=4)

    # Training options
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--vram-gb", type=float, default=8.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)

    # Flags
    parser.add_argument("--skip-graph-gen", action="store_true",
                        help="Skip graph generation, use --graphs-dir")
    parser.add_argument("--train-only", action="store_true",
                        help="Only run training (requires --graphs-dir)")
    parser.add_argument("--test-only", action="store_true",
                        help="Only run comparison")
    parser.add_argument("--resume", action="store_true",
                        help="Resume graph generation / training")
    parser.add_argument("--no-label-embed", action="store_true")
    parser.add_argument("--no-cooc-reg", action="store_true")
    parser.add_argument("--no-amp", action="store_true")

    args = parser.parse_args()

    print("=" * 60)
    print("  v9 Pipeline - Label-Embedding + Dual-Conv Architecture")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    pipeline_log = {"start_time": datetime.now().isoformat()}

    # Determine graphs directory
    if args.graphs_dir:
        graphs_dir = args.graphs_dir
    elif args.skip_graph_gen or args.train_only:
        graphs_dir = str(Path(args.output_dir) / "graphs_v9")
    else:
        graphs_dir = None  # will be set after generation

    # --- Step 1: Graph Generation ---
    if not args.skip_graph_gen and not args.train_only and not args.test_only:
        result = run_graph_generation(
            pdb_dir=args.pdb_dir,
            output_dir=args.output_dir,
            threshold=args.threshold,
            max_neighbors=args.max_neighbors,
            batch_size=args.graph_batch_size,
            workers=args.graph_workers,
            resume=args.resume,
        )
        graphs_dir = result["graphs_dir"]
        pipeline_log["graph_gen"] = result

    if graphs_dir is None:
        print("[ERROR] No graphs directory available. Run graph generation first.")
        sys.exit(1)

    # --- Step 2: Training ---
    if not args.test_only:
        resume_ckpt = None
        if args.resume:
            best = Path(args.output_dir) / "checkpoints" / "best.pt"
            if best.exists():
                resume_ckpt = str(best)

        result = run_training(
            graphs_dir=graphs_dir,
            output_dir=args.output_dir,
            annotation_file=args.annotation_file,
            epochs=args.epochs,
            vram_gb=args.vram_gb,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            lr=args.lr,
            resume=resume_ckpt,
            use_label_embed=not args.no_label_embed,
            use_cooc_reg=not args.no_cooc_reg,
            use_amp=not args.no_amp,
        )
        pipeline_log["training"] = result

    # --- Step 3: Compare ---
    comparison = run_comparison(args.output_dir)
    pipeline_log["comparison"] = comparison

    # Save pipeline log
    log_path = Path(args.output_dir) / "pipeline_log.json"
    with open(log_path, "w") as f:
        json.dump(pipeline_log, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"  v9 Pipeline Complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Log saved: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
