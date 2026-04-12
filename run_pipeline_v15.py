"""
v15 Pipeline Orchestrator

Runs the complete v15 experiment in phases:
  Phase 1: Preprocessing  (run once, skip if artifacts exist)
  Phase 2: Training + Testing

KEY FEATURES:
=============
1. --diagnostic: Quick test with gamma_pos=2.0 fix + simple losses (20 epochs)
2. --esm2-finetune: ESM2 fine-tuning with LoRA or last-layer unfreezing
3. --simple-losses: Drops DPFS/COBC/OWA-ST (cleaner ablation)

Reuses v10 graphs and v11 ESM2 embeddings — no graph reprocessing needed.

Usage:
    # RECOMMENDED: Quick diagnostic run first (gamma_pos fix only)
    python run_pipeline_v15.py --diagnostic

    # Full run with ESM2 LoRA fine-tuning
    python run_pipeline_v15.py --esm2-finetune lora --esm2-lr 1e-5

    # Full run with ESM2 last-layer unfreezing
    python run_pipeline_v15.py --esm2-finetune unfreeze --esm2-unfreeze-layers 2

    # Full run from scratch:
    python run_pipeline_v15.py

    # Skip preprocessing (artifacts already exist):
    python run_pipeline_v15.py --skip-preproc

    # Resume training:
    python run_pipeline_v15.py --skip-preproc --resume

    # Test only:
    python run_pipeline_v15.py --test-only

    # Ablation: no chain pool (equivalent to v11):
    python run_pipeline_v15.py --no-chain-pool --output-dir output_v15_ablation

    # Skip Lin sim (fastest, loses OWA-ST and part of IC-SEL):
    python run_pipeline_v15.py --skip-lin-sim
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def fmt_time(s: float) -> str:
    if s < 60:   return f"{s:.0f}s"
    if s < 3600: return f"{s/60:.1f}m"
    return f"{s/3600:.1f}h"


def run_step(cmd: list, step_name: str) -> bool:
    print(f"\n{'='*70}")
    print(f"  {step_name}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*70}\n")
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n  *** {step_name} FAILED (exit code {result.returncode}) ***")
        return False
    print(f"\n  {step_name} complete in {fmt_time(elapsed)}")
    return True


def main():
    parser = argparse.ArgumentParser(description='v15 Full Pipeline')
    # Paths
    parser.add_argument('--pdb-dir',       type=str, default='pdbs',
                        help='Directory containing raw PDB files')
    parser.add_argument('--graphs-dir',    type=str, default='output_v10/graphs_v10')
    parser.add_argument('--esm2-dir',      type=str, default='output_v11/esm2_embeddings')
    parser.add_argument('--annot-file',    type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv')
    parser.add_argument('--obo-file',      type=str, default='annotations/go-basic.obo')
    parser.add_argument('--train-split',   type=str,
                        default='annotations/nrPDB-GO_2019.06.18_train.txt')
    parser.add_argument('--output-dir',    type=str, default='output_v15')
    # Phase control
    parser.add_argument('--skip-graphs',   action='store_true',
                        help='Skip Phase 0a: graph building (use existing graphs-dir)')
    parser.add_argument('--skip-esm2',     action='store_true',
                        help='Skip Phase 0b: ESM2 extraction (use existing esm2-dir)')
    parser.add_argument('--skip-preproc',  action='store_true',
                        help='Skip Phase 1: preprocessing (use existing artifacts)')
    parser.add_argument('--skip-lin-sim',  action='store_true',
                        help='Skip Lin similarity matrix computation (much faster, '
                             'but OWA-ST and partial IC-SEL will be disabled)')
    parser.add_argument('--resume',        action='store_true',
                        help='Resume training from latest checkpoint')
    parser.add_argument('--test-only',     action='store_true',
                        help='Test only (skip all preprocessing and training)')
    # Graph building options
    parser.add_argument('--dist-threshold', type=float, default=8.0,
                        help='Angstrom distance threshold for edges in graph building')
    parser.add_argument('--graph-workers',  type=int, default=4,
                        help='Parallel workers for graph building')
    # ESM2 options
    parser.add_argument('--esm2-model',    type=str, default='esm2_t33_650M_UR50D',
                        help='ESM2 model name (default: 1280-dim)')
    # Training hyperparameters (forwarded to train_v15.py)
    parser.add_argument('--epochs',     type=int,   default=100)
    parser.add_argument('--batch-size', type=int,   default=12)
    parser.add_argument('--accum-steps', type=int,   default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--lr',         type=float, default=4e-4)
    parser.add_argument('--vram-gb',    type=float, default=8.0)
    parser.add_argument('--patience',   type=int,   default=20)
    parser.add_argument('--num-workers',type=int,   default=2)
    # Ablation flags
    parser.add_argument('--no-chain-pool',  action='store_true')
    parser.add_argument('--no-label-embed', action='store_true')
    parser.add_argument('--no-cooc-reg',    action='store_true')
    parser.add_argument('--no-propagation', action='store_true')
    parser.add_argument('--no-amp',         action='store_true')
    # Diagnostic & ESM2 fine-tuning
    parser.add_argument('--diagnostic',     action='store_true',
                        help='Quick diagnostic: gamma_pos=2.0 fix + simple losses, 20 epochs')
    parser.add_argument('--simple-losses',  action='store_true',
                        help='Use simplified losses (drop DPFS/COBC/OWA-ST)')
    parser.add_argument('--esm2-finetune',  type=str, choices=['lora', 'unfreeze', 'none'],
                        default='none', help='ESM2 fine-tuning mode')
    parser.add_argument('--esm2-rank',      type=int, default=8, help='LoRA rank')
    parser.add_argument('--esm2-unfreeze-layers', type=int, default=2)
    parser.add_argument('--esm2-lr',        type=float, default=1e-5,
                        help='Learning rate for ESM2 (lower than GNN)')
    parser.add_argument('--gnn-lr',         type=float, default=1e-3,
                        help='Learning rate for GNN layers')
    # Full experiment mode
    parser.add_argument('--full-experiment', action='store_true',
                        help='Run all 3 experiments: diagnostic → full v15 → ESM2 LoRA')
    args = parser.parse_args()

    # Apply diagnostic preset
    if args.diagnostic:
        print("="*70)
        print("  DIAGNOSTIC MODE")
        print("  - gamma_pos = 2.0 (already fixed in train_v9.py)")
        print("  - Simple losses (drop DPFS/COBC/OWA-ST)")
        print("  - 20 epochs")
        print("  This tests if the gamma_pos fix alone improves Fmax.")
        print("="*70)
        args.simple_losses = True
        args.epochs = 20
        if args.output_dir == 'output_v15':
            args.output_dir = 'output_v15_diagnostic'

    # Full experiment mode: run all 3 sequentially
    if args.full_experiment:
        run_full_experiment(args)
        return

    pipeline_start = time.time()

    out_dir     = Path(args.output_dir)
    preproc_dir = out_dir / 'preprocessing'
    ckpt_dir    = out_dir / 'checkpoints'
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Save run config ──────────────────────────────────────────
    config_path = out_dir / 'run_config.json'
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"Run config saved → {config_path}")

    python = sys.executable
    script_dir = str(Path(__file__).parent)

    # ════════════════════════════════════════════════════════════
    #  Phase 0a: Build protein graphs from PDB files
    # ════════════════════════════════════════════════════════════

    if args.test_only:
        print("\n[test-only] Skipping all data preparation phases.")
    elif not args.skip_graphs:
        graphs_dir_path = Path(args.graphs_dir)
        complete_marker = graphs_dir_path / 'v10_complete.json'
        partial = graphs_dir_path.exists() and any(graphs_dir_path.glob('*.pt'))

        if complete_marker.exists():
            with open(complete_marker) as _f:
                _m = json.load(_f)
            print(f"\n[Phase 0a] Graphs complete ✓  "
                  f"({_m.get('total_graphs',0):,} graphs, "
                  f"{_m.get('batch_files',0)} batch files) — skipping.")
        elif partial:
            print(f"\n[Phase 0a] Partial graph output detected — resuming from checkpoint…")
            print("\n" + "="*70)
            print("PHASE 0a: Building Protein Graphs (RESUME)")
            print(f"  Input:  {args.pdb_dir}/")
            print(f"  Output: {args.graphs_dir}/")
            print("="*70)
            graphs_cmd = [
                python, str(Path(script_dir) / 'pdb_to_pyg_v10.py'),
                '--pdb-dir',    args.pdb_dir,
                '--output-dir', args.graphs_dir,
                '--threshold',  str(args.dist_threshold),
                '--workers',    str(args.graph_workers),
                '--resume',
            ]
            ok = run_step(graphs_cmd, "Phase 0a: Graph Building (resume)")
            if not ok:
                print("Graph building failed. Aborting pipeline.")
                sys.exit(1)
        else:
            print("\n" + "="*70)
            print("PHASE 0a: Building Protein Graphs from PDB files")
            print(f"  Input:  {args.pdb_dir}/")
            print(f"  Output: {args.graphs_dir}/")
            print("="*70)
            graphs_cmd = [
                python, str(Path(script_dir) / 'pdb_to_pyg_v10.py'),
                '--pdb-dir',    args.pdb_dir,
                '--output-dir', args.graphs_dir,
                '--threshold',  str(args.dist_threshold),
                '--workers',    str(args.graph_workers),
            ]
            ok = run_step(graphs_cmd, "Phase 0a: Graph Building")
            if not ok:
                print("Graph building failed. Aborting pipeline.")
                sys.exit(1)
    else:
        print(f"\n[skip-graphs] Using existing graphs at {args.graphs_dir}")

    # ════════════════════════════════════════════════════════════
    #  Phase 0b: Extract ESM2 embeddings
    # ════════════════════════════════════════════════════════════

    if not args.test_only and not args.skip_esm2:
        esm2_dir_path = Path(args.esm2_dir)
        esm2_complete = esm2_dir_path / 'esm2_complete.json'
        esm2_partial  = esm2_dir_path.exists() and (esm2_dir_path / 'esm2_index.json').exists()

        if esm2_complete.exists():
            with open(esm2_complete) as _f:
                _m = json.load(_f)
            print(f"\n[Phase 0b] ESM2 extraction complete ✓  "
                  f"({_m.get('total_pdbs',0):,} PDBs) — skipping.")
        elif esm2_partial:
            print(f"\n[Phase 0b] Partial ESM2 output detected — resuming from index…")
            print("\n" + "="*70)
            print("PHASE 0b: Extracting ESM2 Embeddings (RESUME)")
            print(f"  Model:  {args.esm2_model}")
            print(f"  Input:  {args.graphs_dir}/")
            print(f"  Output: {args.esm2_dir}/")
            print("="*70)
            esm2_cmd = [
                python, str(Path(script_dir) / 'pdb_to_pyg_v11.py'),
                '--from-graphs',
                '--graphs-dir', args.graphs_dir,
                '--output-dir', args.esm2_dir,
                '--model',      args.esm2_model,
                '--resume',
            ]
            ok = run_step(esm2_cmd, "Phase 0b: ESM2 Extraction (resume)")
            if not ok:
                print("ESM2 extraction failed. Aborting pipeline.")
                sys.exit(1)
        else:
            print("\n" + "="*70)
            print("PHASE 0b: Extracting ESM2 Embeddings")
            print(f"  Model:  {args.esm2_model}")
            print(f"  Input:  {args.graphs_dir}/")
            print(f"  Output: {args.esm2_dir}/")
            print("  NOTE: This requires ~2.5 GB GPU memory and may take several hours.")
            print("="*70)
            esm2_cmd = [
                python, str(Path(script_dir) / 'pdb_to_pyg_v11.py'),
                '--from-graphs',
                '--graphs-dir', args.graphs_dir,
                '--output-dir', args.esm2_dir,
                '--model',      args.esm2_model,
            ]
            ok = run_step(esm2_cmd, "Phase 0b: ESM2 Extraction")
            if not ok:
                print("ESM2 extraction failed. Aborting pipeline.")
                sys.exit(1)
    elif not args.test_only:
        print(f"\n[skip-esm2] Using existing ESM2 embeddings at {args.esm2_dir}")

    # ════════════════════════════════════════════════════════════
    #  Phase 1: Preprocessing
    # ════════════════════════════════════════════════════════════

    if args.test_only:
        pass  # already printed above
    elif not args.skip_preproc:
        print("\n" + "="*70)
        print("PHASE 1: Preprocessing")
        print("  Computes IC weights, Lin similarity matrices,")
        print("  broad CC ancestors, and cross-ontology coupling rules.")
        if args.skip_lin_sim:
            print("  Lin similarity: SKIPPED (--skip-lin-sim)")
        print("="*70)

        preproc_cmd = [
            python, str(Path(script_dir) / 'preprocess_v15.py'),
            '--annot-file',    args.annot_file,
            '--obo-file',      args.obo_file,
            '--train-split',   args.train_split,
            '--output-dir',    str(preproc_dir),
            '--max-depth-broad-cc', '3',
            '--cobc-min-cooc', '10',
            '--cobc-top-k',    '50',
        ]
        if args.skip_lin_sim:
            preproc_cmd.append('--skip-lin-sim')

        ok = run_step(preproc_cmd, "Phase 1: Preprocessing")
        if not ok:
            print("Preprocessing failed. Aborting pipeline.")
            sys.exit(1)
    else:
        print("\n[skip-preproc] Using existing preprocessing artifacts.")
        # Verify artifacts exist
        required = ['ic_bp.npy', 'ic_mf.npy', 'ic_cc.npy',
                    'broad_cc_indices.npy', 'broad_cc_map.npy',
                    'cobc_rules.json', 'vocabulary.json']
        missing = [f for f in required if not (preproc_dir / f).exists()]
        if missing:
            print(f"  WARNING: Missing artifacts: {missing}")
            print(f"  Run without --skip-preproc first to generate them.")

    # ════════════════════════════════════════════════════════════
    #  Phase 2: Training
    # ════════════════════════════════════════════════════════════

    if not args.test_only:
        print("\n" + "="*70)
        print("PHASE 2: Training v15")
        print("="*70)

        # Adjust batch size for ESM2 fine-tuning (requires much more VRAM)
        batch_size = args.batch_size
        accum_steps = args.accum_steps
        if args.esm2_finetune != 'none':
            # ESM2 650M is very memory-intensive - reduce batch size significantly
            if args.vram_gb <= 8.0:
                recommended_batch = 2
            elif args.vram_gb <= 12.0:
                recommended_batch = 4
            else:
                recommended_batch = 6

            if batch_size > recommended_batch:
                # Maintain effective batch size by increasing gradient accumulation
                original_effective = batch_size * accum_steps
                batch_size = recommended_batch
                accum_steps = max(1, original_effective // batch_size)
                print(f"[ESM2 Memory Optimization]")
                print(f"  {args.vram_gb}GB VRAM: batch {args.batch_size} -> {batch_size}, "
                      f"accum {args.accum_steps} -> {accum_steps}")
                print(f"  Effective batch: {original_effective} -> {batch_size * accum_steps}")

        train_cmd = [
            python, str(Path(script_dir) / 'train_v15.py'),
            '--graphs-dir',    args.graphs_dir,
            '--esm2-dir',      args.esm2_dir,
            '--obo-file',      args.obo_file,
            '--annotation-file', args.annot_file,
            '--preproc-dir',   str(preproc_dir),
            '--checkpoint-dir', str(ckpt_dir),
            '--epochs',        str(args.epochs),
            '--batch-size',    str(batch_size),
            '--accum-steps',   str(accum_steps),
            '--lr',            str(args.lr),
            '--vram-gb',       str(args.vram_gb),
            '--patience',      str(args.patience),
            '--num-workers',   str(args.num_workers),
        ]

        if args.resume:
            train_cmd += ['--resume', str(ckpt_dir)]
        if args.no_chain_pool:
            train_cmd.append('--no-chain-pool')
        if args.no_label_embed:
            train_cmd.append('--no-label-embed')
        if args.no_cooc_reg:
            train_cmd.append('--no-cooc-reg')
        if args.no_propagation:
            train_cmd.append('--no-propagation')
        if args.no_amp:
            train_cmd.append('--no-amp')
        # New flags
        if args.simple_losses:
            train_cmd.append('--simple-losses')
        if args.esm2_finetune != 'none':
            train_cmd += ['--esm2-finetune', args.esm2_finetune]
            train_cmd += ['--esm2-lr', str(args.esm2_lr)]
            train_cmd += ['--gnn-lr', str(args.gnn_lr)]
            if args.esm2_finetune == 'lora':
                train_cmd += ['--esm2-rank', str(args.esm2_rank)]
            else:
                train_cmd += ['--esm2-unfreeze-layers', str(args.esm2_unfreeze_layers)]

        ok = run_step(train_cmd, "Phase 2: Training")
        if not ok:
            print("Training failed.")
            sys.exit(1)

    # ════════════════════════════════════════════════════════════
    #  Phase 3: Test-only mode
    # ════════════════════════════════════════════════════════════

    if args.test_only:
        print("\n" + "="*70)
        print("PHASE 3: Test Only")
        print("="*70)

        test_cmd = [
            python, str(Path(script_dir) / 'train_v15.py'),
            '--graphs-dir',    args.graphs_dir,
            '--esm2-dir',      args.esm2_dir,
            '--obo-file',      args.obo_file,
            '--annotation-file', args.annot_file,
            '--preproc-dir',   str(preproc_dir),
            '--checkpoint-dir', str(ckpt_dir),
            '--test-only',
        ]
        if args.no_chain_pool:
            test_cmd.append('--no-chain-pool')
        if args.no_propagation:
            test_cmd.append('--no-propagation')
        if args.no_amp:
            test_cmd.append('--no-amp')

        ok = run_step(test_cmd, "Phase 3: Test")
        if not ok:
            print("Testing failed.")
            sys.exit(1)

    # ── Summary ─────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    results_path = ckpt_dir / 'test_results.json'

    print(f"\n{'='*70}")
    print("v15 PIPELINE COMPLETE")
    print(f"  Total time: {fmt_time(total_time)}")
    print(f"  Output dir: {out_dir}")
    print(f"  Checkpoints: {ckpt_dir}")

    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        print(f"\n  Final Test Results:")
        print(f"  MF Fmax (per-class): {results.get('mf', {}).get('fmax_perclass', 0):.4f}")
        print(f"  BP Fmax (per-class): {results.get('bp', {}).get('fmax_perclass', 0):.4f}")
        print(f"  CC Fmax (per-class): {results.get('cc', {}).get('fmax_perclass', 0):.4f}")
        print(f"  Combined Fmax best:  {results.get('combined_fmax_best', 0):.4f}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
