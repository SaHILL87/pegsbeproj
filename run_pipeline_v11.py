"""
v11 Pipeline Orchestrator - ESM2-Enhanced Inter-Chain Geometry Aware GNN

Runs the complete v11 experiment:
  Step 0: Extract ESM2 per-residue embeddings (from PDB files or v10 graphs)
  Step 1: (Optional) Generate v10 graphs (reuses v10 pipeline if needed)
  Step 2: Train v11 model (v10 + ESM2 gated fusion)
  Step 3: Evaluate and compare with v10 and baselines

v11 reuses v10 graph structure — the only new data is ESM2 embeddings.

Usage:
    # Full pipeline (extract ESM2 from PDB files, then train):
    python run_pipeline_v11.py --pdb-dir pdbs --output-dir output_v11 --graphs-dir output_v10/graphs_v10

    # Extract ESM2 from existing v10 graphs (no PDB files needed):
    python run_pipeline_v11.py --esm2-from-graphs --output-dir output_v11 --graphs-dir output_v10/graphs_v10

    # Skip ESM2 extraction (already done), just train:
    python run_pipeline_v11.py --skip-esm2 --output-dir output_v11 --graphs-dir output_v10/graphs_v10

    # Resume training:
    python run_pipeline_v11.py --skip-esm2 --output-dir output_v11 --graphs-dir output_v10/graphs_v10 --resume

    # Compare only:
    python run_pipeline_v11.py --test-only --output-dir output_v11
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
# STEP 0: ESM2 Embedding Extraction
# =========================================================================

def run_esm2_extraction(
    output_dir: str,
    pdb_dir: str = None,
    graphs_dir: str = None,
    esm2_model: str = "esm2_t33_650M_UR50D",
    device: str = "cuda",
    resume: bool = True,
) -> dict:
    """
    Extract ESM2 per-residue embeddings.

    Two modes:
      1. from-pdb: Read PDB files and extract chain sequences
      2. from-graphs: Recover sequences from v10 graph one-hot features
    """
    print("\n" + "=" * 60)
    print("STEP 0: Extract ESM2 Per-Residue Embeddings")
    print("=" * 60)

    from pdb_to_pyg_v11 import (
        ESM2ExtractorV11,
        ESM2_MODELS,
        extract_from_pdb_files,
        extract_from_graph_files,
    )

    esm2_dir = Path(output_dir) / "esm2_embeddings"
    esm2_dir.mkdir(parents=True, exist_ok=True)

    model_info = ESM2_MODELS[esm2_model]
    print(f"  ESM2 model:       {esm2_model}")
    print(f"  Embedding dim:    {model_info['dim']}")
    print(f"  Model params:     {model_info['params']}")
    print(f"  Device:           {device}")
    print(f"  Output dir:       {esm2_dir}")

    start_time = time.time()

    # Create extractor (loads ESM2 model into memory)
    extractor = ESM2ExtractorV11(
        model_name=esm2_model,
        device=device,
        max_length=1022,
        half_precision=True,
    )

    if pdb_dir is not None and Path(pdb_dir).exists():
        print(f"\n  Mode: Extract from PDB files ({pdb_dir})")
        extract_from_pdb_files(
            pdb_dir=pdb_dir,
            output_dir=str(esm2_dir),
            extractor=extractor,
            resume=resume,
        )
    elif graphs_dir is not None and Path(graphs_dir).exists():
        print(f"\n  Mode: Extract from v10 graph files ({graphs_dir})")
        extract_from_graph_files(
            graphs_dir=graphs_dir,
            output_dir=str(esm2_dir),
            extractor=extractor,
            resume=resume,
        )
    else:
        print("  [ERROR] No PDB directory or graphs directory available!")
        return {"error": "No input data for ESM2 extraction"}

    # Free GPU memory
    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.time() - start_time

    # Read index for stats
    index_file = esm2_dir / "esm2_index.json"
    stats = {}
    if index_file.exists():
        with open(index_file) as f:
            index = json.load(f)
        stats = index.get('stats', {})

    print(f"\n  ESM2 extraction complete in {format_time(elapsed)}")

    return {
        "esm2_dir": str(esm2_dir),
        "esm2_model": esm2_model,
        "esm2_dim": model_info['dim'],
        "total_pdbs": stats.get('total_pdbs', 0),
        "total_residues": stats.get('total_residues', 0),
        "skipped": stats.get('skipped', 0),
        "elapsed_time": elapsed,
    }


# =========================================================================
# STEP 1: (Optional) Graph Generation — delegates to v10
# =========================================================================

def run_graph_generation(
    pdb_dir: str,
    output_dir: str,
    **kwargs,
) -> dict:
    """Generate v10 multi-chain graphs (reuses v10 pipeline)."""
    print("\n" + "=" * 60)
    print("STEP 1: Generate v10 Multi-Chain Graphs (reused for v11)")
    print("=" * 60)

    # Delegate to v10 pipeline
    from run_pipeline_v10 import run_graph_generation as v10_graph_gen
    return v10_graph_gen(
        pdb_dir=pdb_dir,
        output_dir=output_dir,
        **kwargs,
    )


# =========================================================================
# STEP 2: Training (v11 model with ESM2 gated fusion)
# =========================================================================

def run_training(
    graphs_dir: str,
    output_dir: str,
    annotation_file: str,
    esm2_dir: str = None,
    esm2_dim: int = 1280,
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
    """Train v11 model."""
    print("\n" + "=" * 60)
    print("STEP 2: Train v11 Model (ESM2-Enhanced Inter-Chain Geometry Aware)")
    print("=" * 60)

    from dataset_v11 import get_dataloaders_v11
    from model_v11 import create_v11_model, count_parameters, count_layer_parameters
    from train_v11 import TrainerV11
    from config import TrainingConfig, MemoryConfig

    # VRAM-based defaults (same as v10)
    if batch_size is None:
        batch_size = 16 if vram_gb >= 8.0 else (4 if vram_gb >= 6.0 else 2)
    if accum_steps is None:
        accum_steps = 2 if vram_gb >= 8.0 else (4 if vram_gb >= 6.0 else 8)

    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Graphs dir:       {graphs_dir}")
    print(f"  ESM2 dir:         {esm2_dir or 'NOT PROVIDED'}")
    print(f"  ESM2 dim:         {esm2_dim}")
    print(f"  Checkpoint dir:   {checkpoint_dir}")
    print(f"  VRAM:             {vram_gb} GB")
    print(f"  Batch size:       {batch_size}")
    print(f"  Accum steps:      {accum_steps}")
    print(f"  Effective batch:  {batch_size * accum_steps}")
    print(f"  Learning rate:    {lr}")
    print(f"  Label embed:      {use_label_embed}")
    print(f"  Cooc regularizer: {use_cooc_reg}")
    print(f"  AMP:              {use_amp}")

    # Dataloaders (v11 = v10 + ESM2)
    print("\n  Creating v11 data loaders (v10 graphs + ESM2 embeddings)...")
    eval_batch_size = max(batch_size // 2, 1)
    train_loader, val_loader, test_loader, train_dataset, esm2_loader = get_dataloaders_v11(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        esm2_dir=esm2_dir,
        esm2_dim=esm2_dim,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
    )

    print(f"    Train: {len(train_loader.dataset)}")
    print(f"    Val:   {len(val_loader.dataset)}")
    print(f"    Test:  {len(test_loader.dataset)}")
    print(f"    Batch: train={batch_size}, eval={eval_batch_size}")

    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    print(f"    Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")

    if esm2_loader:
        print(f"    ESM2: available={esm2_loader.available}, dim={esm2_loader.esm_dim}")
    else:
        print(f"    ESM2: NOT AVAILABLE (v10 fallback)")

    # Determine ESM2 dim from loader
    actual_esm_dim = esm2_loader.esm_dim if esm2_loader else esm2_dim

    # Build co-occurrence annotations for regularization (FIXED call)
    annotations_mf = annotations_bp = annotations_cc = None
    go_list_mf = go_list_bp = go_list_cc = None

    if use_cooc_reg:
        print("\n  Preparing co-occurrence regularization...")
        cooc_annotations = train_dataset.parser.annotations
        annotations_mf = {gid: annot.get('mf', []) for gid, annot in cooc_annotations.items()}
        annotations_bp = {gid: annot.get('bp', []) for gid, annot in cooc_annotations.items()}
        annotations_cc = {gid: annot.get('cc', []) for gid, annot in cooc_annotations.items()}
        go_list_mf = train_dataset.parser.mf_terms
        go_list_bp = train_dataset.parser.bp_terms
        go_list_cc = train_dataset.parser.cc_terms

    # Create v11 model
    print("\n  Creating v11 model (chain embedding + dual-conv + ESM2 gated fusion)...")
    model = create_v11_model(
        n_mf=num_mf,
        n_bp=num_bp,
        n_cc=num_cc,
        vram_gb=vram_gb,
        esm_dim=actual_esm_dim,
        use_label_embed=use_label_embed,
    )
    print(f"    Parameters: {count_parameters(model):,}")
    print(f"    Chain emb dim: {model.config['chain_emb_dim']}")
    print(f"    ESM2 dim: {model.config['esm_dim']}")

    print(f"\n    Parameter breakdown:")
    for name, count in count_layer_parameters(model).items():
        pct = 100.0 * count / count_parameters(model)
        print(f"      {name}: {count:,} ({pct:.1f}%)")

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
    trainer = TrainerV11(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        memory_config=memory_config,
        checkpoint_dir=str(checkpoint_dir),
        annotations_mf=annotations_mf,
        annotations_bp=annotations_bp,
        annotations_cc=annotations_cc,
        go_list_mf=go_list_mf,
        go_list_bp=go_list_bp,
        go_list_cc=go_list_cc,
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

    # Log ESM2 loader stats
    if esm2_loader:
        esm_stats = esm2_loader.get_stats()
        print(f"  ESM2 loader stats: {esm_stats}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "elapsed_time": elapsed,
        "best_val_fmax": trainer.best_val_fmax,
        "test_results": test_results,
    }


# =========================================================================
# STEP 3: Compare v11 with baselines
# =========================================================================

def run_comparison(output_dir: str) -> dict:
    """Compare v11 with v10 and prior versions."""
    print("\n" + "=" * 60)
    print("STEP 3: Compare v11 with Baselines")
    print("=" * 60)

    v11_path = Path(output_dir) / "checkpoints" / "test_results.json"
    baselines = {
        "v7": Path("output_v7") / "checkpoints" / "test_results.json",
        "v9": Path("output_v9") / "checkpoints" / "test_results.json",
        "v10": Path("output_v10") / "checkpoints" / "test_results.json",
    }

    if not v11_path.exists():
        print("  v11 results not found, skipping comparison")
        return {}

    with open(v11_path) as f:
        v11 = json.load(f)

    comparison = {"v11": v11}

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

    for ver in ["v7", "v9", "v10", "v11"]:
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

    # Highlight v10 vs v11 delta
    if "v10" in comparison:
        print(f"\n  --- v10 → v11 Delta (ESM2 Enhancement) ---")
        for ont in ['mf', 'bp', 'cc']:
            v10_fmax = float(comparison['v10'].get(ont, {}).get('fmax_perclass',
                            comparison['v10'].get(ont, {}).get('fmax', 0)) or 0)
            v11_fmax = float(v11.get(ont, {}).get('fmax_perclass',
                             v11.get(ont, {}).get('fmax', 0)) or 0)
            delta = v11_fmax - v10_fmax
            direction = "+" if delta > 0 else ""
            print(f"    {ont.upper()}: {direction}{delta:.4f}")

        v10_combined = sum(
            float(comparison['v10'].get(ont, {}).get('fmax_perclass',
                  comparison['v10'].get(ont, {}).get('fmax', 0)) or 0)
            for ont in ['mf', 'bp', 'cc']
        ) / 3.0
        v11_combined = float(v11.get('combined_fmax_perclass', 0))
        delta = v11_combined - v10_combined
        direction = "+" if delta > 0 else ""
        print(f"    Combined: {direction}{delta:.4f}")

    # ESM2-specific info
    esm_coverage = v11.get('esm2_test_coverage', 0)
    esm_dim = v11.get('esm2_dim', 0)
    print(f"\n  v11 ESM2 info:")
    print(f"    Embedding dim:    {esm_dim}")
    print(f"    Test coverage:    {100*esm_coverage:.1f}%")

    report_path = Path(output_dir) / "v11_comparison.json"
    with open(report_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\n  Comparison saved to: {report_path}")

    return comparison


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="v11 Pipeline - ESM2-Enhanced Inter-Chain Geometry Aware GNN"
    )
    parser.add_argument("--pdb-dir", type=str, default="pdbs",
                        help="Directory with PDB/CIF files (for ESM2 extraction)")
    parser.add_argument("--output-dir", type=str, default="output_v11",
                        help="Output directory for all v11 artifacts")
    parser.add_argument("--graphs-dir", type=str, default="output_v10/graphs_v10",
                        help="Pre-built v10 graphs (reused for v11)")
    parser.add_argument("--annotation-file", type=str,
                        default="annotations/nrPDB-GO_2019.06.18_annot.tsv")

    # ESM2 options
    parser.add_argument("--esm2-model", type=str, default="esm2_t33_650M_UR50D",
                        choices=["esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D",
                                 "esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"],
                        help="ESM2 model variant (default: esm2_t33_650M_UR50D)")
    parser.add_argument("--esm2-device", type=str, default="cuda",
                        help="Device for ESM2 extraction")
    parser.add_argument("--esm2-from-graphs", action="store_true",
                        help="Extract ESM2 from v10 graph one-hot features (no PDB needed)")
    parser.add_argument("--skip-esm2", action="store_true",
                        help="Skip ESM2 extraction (use existing embeddings)")

    # Training options
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--vram-gb", type=float, default=8.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)

    # Flags
    parser.add_argument("--skip-graph-gen", action="store_true",
                        help="Skip v10 graph generation (default: uses --graphs-dir)")
    parser.add_argument("--train-only", action="store_true",
                        help="Only run training (requires --graphs-dir)")
    parser.add_argument("--test-only", action="store_true",
                        help="Only run comparison")
    parser.add_argument("--resume", action="store_true",
                        help="Resume ESM2 extraction / training")
    parser.add_argument("--no-label-embed", action="store_true")
    parser.add_argument("--no-cooc-reg", action="store_true")
    parser.add_argument("--no-amp", action="store_true")

    # Graph generation (if needed)
    parser.add_argument("--gen-graphs", action="store_true",
                        help="Generate v10 graphs (only if not already available)")
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--max-neighbors", type=int, default=32)
    parser.add_argument("--graph-workers", type=int, default=4)

    args = parser.parse_args()

    # Determine ESM2 dim from model choice
    from pdb_to_pyg_v11 import ESM2_MODELS
    esm2_dim = ESM2_MODELS[args.esm2_model]['dim']

    print("=" * 60)
    print("  v11 Pipeline - ESM2-Enhanced Inter-Chain Geometry Aware GNN")
    print("  Building on v10 with ESM2 per-residue embeddings")
    print("  Key additions:")
    print(f"    - ESM2 model: {args.esm2_model} ({esm2_dim}-dim)")
    print("    - Gated fusion: learned per-node ESM2/handcrafted weighting")
    print("    - Reuses v10 graph structure (no regen needed)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    pipeline_log = {
        "start_time": datetime.now().isoformat(),
        "version": "v11",
        "esm2_model": args.esm2_model,
        "esm2_dim": esm2_dim,
    }

    graphs_dir = args.graphs_dir
    esm2_dir = str(Path(args.output_dir) / "esm2_embeddings")

    # --- Step 0: ESM2 Extraction ---
    if not args.skip_esm2 and not args.test_only and not args.train_only:
        esm2_source = None
        if args.esm2_from_graphs:
            esm2_source = "graphs"
        elif args.pdb_dir and Path(args.pdb_dir).exists():
            esm2_source = "pdb"
        elif graphs_dir and Path(graphs_dir).exists():
            # Fallback to graphs if PDB dir doesn't exist
            esm2_source = "graphs"
            print(f"  [INFO] PDB dir not found, extracting ESM2 from graphs instead")

        if esm2_source == "pdb":
            result = run_esm2_extraction(
                output_dir=args.output_dir,
                pdb_dir=args.pdb_dir,
                esm2_model=args.esm2_model,
                device=args.esm2_device,
                resume=args.resume,
            )
        elif esm2_source == "graphs":
            result = run_esm2_extraction(
                output_dir=args.output_dir,
                graphs_dir=graphs_dir,
                esm2_model=args.esm2_model,
                device=args.esm2_device,
                resume=args.resume,
            )
        else:
            print("  [WARN] No data source for ESM2 extraction. Skipping.")
            result = {}

        pipeline_log["esm2_extraction"] = result
        if "esm2_dir" in result:
            esm2_dir = result["esm2_dir"]

    # --- Step 1: (Optional) Graph Generation ---
    if args.gen_graphs and not args.test_only:
        result = run_graph_generation(
            pdb_dir=args.pdb_dir,
            output_dir=args.output_dir,
            threshold=args.threshold,
            max_neighbors=args.max_neighbors,
            workers=args.graph_workers,
            resume=args.resume,
        )
        graphs_dir = result["graphs_dir"]
        pipeline_log["graph_gen"] = result

    if not graphs_dir or not Path(graphs_dir).exists():
        print(f"[ERROR] Graphs directory not found: {graphs_dir}")
        print("  Run with --gen-graphs to generate, or provide valid --graphs-dir")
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
            esm2_dir=esm2_dir,
            esm2_dim=esm2_dim,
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
    print(f"  v11 Pipeline Complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Log saved: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
