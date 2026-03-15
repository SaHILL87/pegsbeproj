"""
v10 Pipeline Orchestrator - Inter-Chain Geometry Aware GNN

Runs the complete v10 experiment:
1. Generate v10 multi-chain graphs (one per PDB, inter-chain edges, chain_idx)
2. Train v10 model (dual-conv + chain embedding + label embeddings)
3. Evaluate and compare with v9 and other baselines

Key changes from v9 pipeline:
  - Graph generation uses pdb_to_pyg_v10 (per-PDB graphs, not per-chain)
  - max_neighbors increased to 32 (was 20 in v9)
  - Training uses model_v10 and dataset_v10
  - Batch size halved for memory safety
  - Comparison includes v9

Usage:
    python run_pipeline_v10.py --pdb-dir pdbs --output-dir output_v10
    python run_pipeline_v10.py --pdb-dir pdbs --output-dir output_v10 --resume
    python run_pipeline_v10.py --skip-graph-gen --output-dir output_v10 --graphs-dir output_v10/graphs_v10
    python run_pipeline_v10.py --train-only --output-dir output_v10 --graphs-dir output_v10/graphs_v10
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
# STEP 1: Graph Generation (v10 multi-chain)
# =========================================================================

def run_graph_generation(
    pdb_dir: str,
    output_dir: str,
    threshold: float = 10.0,
    max_neighbors: int = 32,
    min_nodes: int = 10,
    max_nodes: int = 5000,
    batch_size: int = 100,
    workers: int = 4,
    resume: bool = False
) -> dict:
    """Generate v10 multi-chain graphs from PDB files."""
    print("\n" + "=" * 60)
    print("STEP 1: Generate v10 Multi-Chain Graphs")
    print("=" * 60)

    from pdb_to_pyg_v10 import V10_NODE_DIM, V10_EDGE_DIM

    graphs_dir = Path(output_dir) / "graphs_v10"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print(f"  PDB directory:    {pdb_dir}")
    print(f"  Output graphs:    {graphs_dir}")
    print(f"  Threshold:        {threshold} A")
    print(f"  Max neighbors:    {max_neighbors} (was 20 in v9)")
    print(f"  Node dim:         {V10_NODE_DIM}")
    print(f"  Edge dim:         {V10_EDGE_DIM}")
    print(f"  Graph type:       Per-PDB (multi-chain merged)")
    print(f"  Workers:          {workers}")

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

    from pdb_to_pyg_v10 import (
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
    multi_chain_count = 0
    single_chain_count = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_pdb, str(p), args): p for p in remaining}

        with tqdm(total=len(futures), desc="Building v10 multi-chain graphs") as pbar:
            for fut in as_completed(futures):
                try:
                    graphs = fut.result()
                    for g in graphs:
                        if g.graph_id in processed_graphs:
                            continue
                        all_graphs.append(g)
                        processed_graphs.add(g.graph_id)
                        total_new += 1

                        # Track multi vs single chain stats
                        num_chains = getattr(g, 'num_chains', 1)
                        if num_chains > 1:
                            multi_chain_count += 1
                        else:
                            single_chain_count += 1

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
    print(f"  New graphs:         {total_new}")
    print(f"  Total graphs:       {len(processed_graphs)}")
    print(f"  Multi-chain PDBs:   {multi_chain_count}")
    print(f"  Single-chain PDBs:  {single_chain_count}")
    print(f"  Batch files:        {batch_num}")
    print(f"  Failed:             {failed}")

    gc.collect()

    return {
        "graphs_dir": str(graphs_dir),
        "total_graphs": len(processed_graphs),
        "multi_chain_count": multi_chain_count,
        "single_chain_count": single_chain_count,
        "batch_files": batch_num,
        "failed": failed,
        "elapsed_time": elapsed,
    }


# =========================================================================
# STEP 2: Training (v10 model with chain embedding)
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
    """Train v10 model."""
    print("\n" + "=" * 60)
    print("STEP 2: Train v10 Model (Inter-Chain Geometry Aware)")
    print("=" * 60)

    from dataset_v10 import get_dataloaders_v10
    from model_v10 import create_v10_model, count_parameters, V10_NODE_DIM, V10_EDGE_DIM
    from train_v10 import TrainerV10
    from config import TrainingConfig, MemoryConfig

    # VRAM-based defaults (halved from v9)
    if batch_size is None:
        batch_size = 16 if vram_gb >= 8.0 else (4 if vram_gb >= 6.0 else 2)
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

    # Dataloaders (v10 PDB-level annotation aggregation)
    print("\n  Creating v10 data loaders (PDB-level annotations)...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders_v10(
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
            from train_v9 import build_cooccurrence_embeddings
            init_mf, init_bp, init_cc = build_cooccurrence_embeddings(
                train_loader, num_mf, num_bp, num_cc,
                emb_dim=192 if vram_gb >= 8.0 else 128
            )
            print("    Co-occurrence embeddings ready")
        except Exception as e:
            print(f"    [WARN] Could not build co-occurrence embeddings: {e}")
            print("    Falling back to random initialization")

    # Model
    print("\n  Creating v10 model (chain embedding + dual-conv)...")
    model = create_v10_model(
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
    print(f"    Chain emb dim: {model.config['chain_emb_dim']}")
    print(f"    Max chains: {model.config['max_chains']}")

    # Training config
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
        max_batch_memory_mb=3000.0 if vram_gb >= 8.0 else 2000.0,
        clear_cache_every=50,
    )

    # Trainer
    trainer = TrainerV10(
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
        trainer.load_checkpoint(resume, num_epochs=epochs)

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
        "best_val_fmax": trainer.best_val_fmax,
        "test_results": test_results,
    }


# =========================================================================
# STEP 3: Compare v10 with baselines
# =========================================================================

def run_comparison(output_dir: str) -> dict:
    """Compare v10 with prior versions."""
    print("\n" + "=" * 60)
    print("STEP 3: Compare v10 with Baselines")
    print("=" * 60)

    v10_path = Path(output_dir) / "checkpoints" / "test_results.json"
    baselines = {
        "v7": Path("output_v7") / "checkpoints" / "test_results.json",
        "v8": Path("output_v8") / "checkpoints" / "test_results.json",
        "v9": Path("output_v9") / "checkpoints" / "test_results.json",
    }

    if not v10_path.exists():
        print("  v10 results not found, skipping comparison")
        return {}

    with open(v10_path) as f:
        v10 = json.load(f)

    comparison = {"v10": v10}

    for name, path in baselines.items():
        if path.exists():
            with open(path) as f:
                comparison[name] = json.load(f)
            print(f"  Loaded {name} results from {path}")
        else:
            print(f"  {name} results not found at {path}")

    # Print comparison table
    print(f"\n  {'Version':<10}", end="")
    for ont in ['MF', 'BP', 'CC', 'Combined']:
        print(f"{ont:>12}", end="")
    print()
    print("  " + "-" * 58)

    for ver in ["v7", "v8", "v9", "v10"]:
        if ver in comparison:
            res = comparison[ver]
            vals = []
            print(f"  {ver:<10}", end="")
            for ont in ['mf', 'bp', 'cc']:
                fmax = res.get(ont, {}).get('fmax_perclass',
                       res.get(ont, {}).get('fmax', 0))
                fmax_val = float(fmax) if fmax else 0.0
                vals.append(fmax_val)
                print(f"{fmax_val:>12.4f}", end="")
            combined = sum(vals) / max(len(vals), 1)
            print(f"{combined:>12.4f}")

    # Highlight v9 vs v10 delta
    if "v9" in comparison:
        print(f"\n  --- v9 → v10 Delta ---")
        for ont in ['mf', 'bp', 'cc']:
            v9_fmax = float(comparison['v9'].get(ont, {}).get('fmax_perclass',
                            comparison['v9'].get(ont, {}).get('fmax', 0)) or 0)
            v10_fmax = float(v10.get(ont, {}).get('fmax_perclass',
                             v10.get(ont, {}).get('fmax', 0)) or 0)
            delta = v10_fmax - v9_fmax
            direction = "+" if delta > 0 else ""
            print(f"    {ont.upper()}: {direction}{delta:.4f}")

    report_path = Path(output_dir) / "v10_comparison.json"
    with open(report_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\n  Comparison saved to: {report_path}")

    return comparison


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="v10 Pipeline - Inter-Chain Geometry Aware GNN")
    parser.add_argument("--pdb-dir", type=str, default="pdbs",
                        help="Directory with PDB/CIF files")
    parser.add_argument("--output-dir", type=str, default="output_v10",
                        help="Output directory for all v10 artifacts")
    parser.add_argument("--graphs-dir", type=str, default=None,
                        help="Use pre-built graphs (skip graph generation)")
    parser.add_argument("--annotation-file", type=str,
                        default="annotations/nrPDB-GO_2019.06.18_annot.tsv")

    # Graph generation options
    parser.add_argument("--threshold", type=float, default=10.0,
                        help="Distance threshold in Angstroms (same as v9)")
    parser.add_argument("--max-neighbors", type=int, default=32,
                        help="Max neighbors per node (was 20 in v9)")
    parser.add_argument("--graph-batch-size", type=int, default=100)
    parser.add_argument("--graph-workers", type=int, default=4)

    # Training options
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--vram-gb", type=float, default=8.0)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Training batch size (defaults halved from v9)")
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
    print("  v10 Pipeline - Inter-Chain Geometry Aware GNN")
    print("  Key changes from v9:")
    print("    - One graph per PDB (merged chains)")
    print("    - Inter-chain edges within distance threshold")
    print("    - Learned chain embedding (8-dim)")
    print("    - Neighbor hard cap: 32 (was 20)")
    print("    - Batch size halved for memory safety")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    pipeline_log = {"start_time": datetime.now().isoformat(), "version": "v10"}

    # Determine graphs directory
    if args.graphs_dir:
        graphs_dir = args.graphs_dir
    elif args.skip_graph_gen or args.train_only:
        graphs_dir = str(Path(args.output_dir) / "graphs_v10")
    else:
        graphs_dir = None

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
            latest = Path(args.output_dir) / "checkpoints" / "latest.pt"
            best = Path(args.output_dir) / "checkpoints" / "best.pt"
            if latest.exists():
                resume_ckpt = str(latest)
            elif best.exists():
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
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(pipeline_log, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"  v10 Pipeline Complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Log saved: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
