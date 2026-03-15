"""
Main Pipeline Orchestrator for Protein Function Prediction

This script coordinates the entire workflow:
1. Create representative PDB subset (based on GO term coverage)
2. Convert subset PDB files to PyG graphs (memory-efficient)
3. Train the model
4. Evaluate and generate predictions

Usage:
    python run_pipeline.py --step all        # Run entire pipeline
    python run_pipeline.py --step subset     # Only create PDB subset
    python run_pipeline.py --step graphs     # Only convert PDB to graphs
    python run_pipeline.py --step train      # Only train model
    python run_pipeline.py --step evaluate   # Only evaluate model
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


def check_dependencies():
    """Check that all required packages are installed."""
    required = [
        'torch',
        'torch_geometric',
        'numpy',
        'scipy',
        'Bio',  # BioPython
        'sklearn',
        'tqdm'
    ]
    
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"ERROR: Missing required packages: {missing}")
        print("Install with: pip install " + " ".join(
            ['biopython' if p == 'Bio' else p for p in missing]
        ))
        return False
    
    return True


def check_cuda():
    """Check CUDA availability and report GPU info."""
    print("\n=== CUDA Check ===")
    
    if torch.cuda.is_available():
        print(f"CUDA available: Yes")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Memory: {total_mem:.2f} GB")
        return True
    else:
        print("CUDA available: No (will use CPU - training will be slow)")
        return False


def step_create_pdb_subset(
    pdb_dir: str,
    annotation_file: str,
    output_dir: str,
    target_size_gb: float = 1.0
):
    """Step 1: Create representative PDB subset."""
    print("\n" + "="*60)
    print("STEP 1: Creating representative PDB subset")
    print("="*60)
    
    from subset_sampler import create_pdb_subset
    
    start_time = time.time()
    
    manifest = create_pdb_subset(
        pdb_dir=pdb_dir,
        annotation_file=annotation_file,
        output_dir=output_dir,
        target_size_gb=target_size_gb,
        copy_files=True
    )
    
    elapsed = time.time() - start_time
    
    print(f"\nPDB subset created in {elapsed/60:.1f} minutes")
    print(f"Selected {manifest['statistics']['num_selected']} PDB files")
    print(f"Total size: {manifest['statistics']['total_size_gb']:.2f} GB")
    print(f"GO term coverage: {manifest['statistics']['term_coverage_pct']:.1f}%")
    
    return manifest


def step_convert_graphs(pdb_dir: str, output_dir: str, batch_size: int = 100):
    """Step 2: Convert PDB files to PyG graphs."""
    print("\n" + "="*60)
    print("STEP 2: Converting PDB files to PyG graphs")
    print("="*60)
    
    from pdb_to_pyg_v2 import convert_pdb_folder
    from config import GraphConfig
    
    config = GraphConfig()
    
    start_time = time.time()
    
    stats = convert_pdb_folder(
        pdb_dir=pdb_dir,
        output_dir=output_dir,
        threshold=config.distance_threshold,
        max_neighbors=config.max_neighbors,
        batch_size=batch_size
    )
    
    elapsed = time.time() - start_time
    
    print(f"\nGraph conversion completed in {elapsed/60:.1f} minutes")
    print(f"Stats: {stats}")
    
    return stats


def step_train(
    graphs_dir: str,
    annotation_file: str,
    checkpoint_dir: str,
    batch_size: int = 8,
    epochs: int = 100,
    hidden_channels: int = 128,
    use_lite: bool = False,
    resume_from: str = None
):
    """Step 3: Train the model."""
    print("\n" + "="*60)
    print("STEP 3: Training model")
    print("="*60)
    
    from train_v2 import train_model
    
    start_time = time.time()
    
    history, test_metrics = train_model(
        graphs_dir=graphs_dir,
        annotation_file=annotation_file,
        checkpoint_dir=checkpoint_dir,
        batch_size=batch_size,
        hidden_channels=hidden_channels,
        num_epochs=epochs,
        use_lite_model=use_lite,
        resume_from=resume_from
    )
    
    elapsed = time.time() - start_time
    
    print(f"\nTraining completed in {elapsed/60:.1f} minutes")
    
    return history, test_metrics


def compute_evaluation_metrics(
    y_true: 'np.ndarray', 
    y_pred: 'np.ndarray', 
    prefix: str
) -> dict:
    """Compute comprehensive metrics for multi-label classification."""
    import numpy as np
    from sklearn.metrics import precision_recall_curve, auc, average_precision_score
    
    results = {}
    
    # Per-class statistics
    n_samples, n_classes = y_true.shape
    n_positives = np.sum(y_true, axis=0)
    n_predictions_05 = np.sum(y_pred >= 0.5, axis=0)
    
    results[f'{prefix}_n_samples'] = n_samples
    results[f'{prefix}_n_classes'] = n_classes
    results[f'{prefix}_n_positive_labels'] = int(np.sum(y_true))
    results[f'{prefix}_avg_labels_per_sample'] = float(np.mean(np.sum(y_true, axis=1)))
    
    # Prediction statistics
    results[f'{prefix}_pred_mean'] = float(np.mean(y_pred))
    results[f'{prefix}_pred_std'] = float(np.std(y_pred))
    results[f'{prefix}_pred_median'] = float(np.median(y_pred))
    results[f'{prefix}_pred_max'] = float(np.max(y_pred))
    results[f'{prefix}_pred_min'] = float(np.min(y_pred))
    
    # Fmax calculation (sweep thresholds)
    best_fmax = 0.0
    best_thresh = 0.5
    fmax_precision = 0.0
    fmax_recall = 0.0
    
    for thresh in np.arange(0.01, 0.95, 0.01):
        y_binary = (y_pred >= thresh).astype(np.float32)
        tp = np.sum(y_true * y_binary)
        fp = np.sum((1 - y_true) * y_binary)
        fn = np.sum(y_true * (1 - y_binary))
        
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        
        if f1 > best_fmax:
            best_fmax = f1
            best_thresh = thresh
            fmax_precision = prec
            fmax_recall = rec
    
    results[f'{prefix}_fmax'] = float(best_fmax)
    results[f'{prefix}_fmax_thresh'] = float(best_thresh)
    results[f'{prefix}_fmax_precision'] = float(fmax_precision)
    results[f'{prefix}_fmax_recall'] = float(fmax_recall)
    
    # Metrics at different thresholds
    for thresh in [0.1, 0.2, 0.3, 0.5]:
        y_binary = (y_pred >= thresh).astype(np.float32)
        tp = np.sum(y_true * y_binary)
        fp = np.sum((1 - y_true) * y_binary)
        fn = np.sum(y_true * (1 - y_binary))
        
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        
        results[f'{prefix}_precision@{thresh}'] = float(prec)
        results[f'{prefix}_recall@{thresh}'] = float(rec)
        results[f'{prefix}_f1@{thresh}'] = float(f1)
    
    # AUPRC (average precision)
    try:
        # Macro-averaged (per-class then average)
        valid_classes = np.where(n_positives > 0)[0]
        if len(valid_classes) > 0:
            ap_scores = []
            for i in valid_classes:
                ap = average_precision_score(y_true[:, i], y_pred[:, i])
                if not np.isnan(ap):
                    ap_scores.append(ap)
            results[f'{prefix}_macro_auprc'] = float(np.mean(ap_scores)) if ap_scores else 0.0
        
        # Micro-averaged
        results[f'{prefix}_micro_auprc'] = float(average_precision_score(
            y_true.ravel(), y_pred.ravel()
        ))
    except Exception:
        results[f'{prefix}_macro_auprc'] = 0.0
        results[f'{prefix}_micro_auprc'] = 0.0
    
    return results


def step_evaluate(
    graphs_dir: str,
    annotation_file: str,
    checkpoint_path: str,
    output_dir: str = 'output',
    batch_size: int = 4
):
    """Step 4: Comprehensive model evaluation with detailed metrics."""
    print("\n" + "="*60)
    print("STEP 4: Evaluating model")
    print("="*60)
    
    import numpy as np
    from torch.utils.data import DataLoader as TorchDataLoader
    from tqdm import tqdm
    from pathlib import Path
    
    from dataset import ProteinGODataset, create_data_splits, custom_collate
    from go_annotations import GOAnnotationParser
    
    # Try to import stable model first, fall back to model_v2
    try:
        from model_stable import create_stable_model
        HAS_STABLE = True
    except ImportError:
        HAS_STABLE = False
    from model_v2 import create_model
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"  Trained for {checkpoint.get('epoch', 'unknown')} epochs")
    print(f"  Best val loss: {checkpoint.get('best_val_loss', 'unknown')}")
    
    # Parse annotations
    parser = GOAnnotationParser(annotation_file)
    num_mf = parser.num_mf
    num_bp = parser.num_bp
    num_cc = parser.num_cc
    print(f"  Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Get graph IDs from graph_index.json
    graph_index_path = Path(graphs_dir) / 'graph_index.json'
    if graph_index_path.exists():
        with open(graph_index_path, 'r') as f:
            graph_index = json.load(f)
        available_graph_ids = set(graph_index.keys())
    else:
        available_graph_ids = None
    
    # Get test split
    annotation_ids = set(parser.get_graph_ids())
    if available_graph_ids:
        graph_ids = list(annotation_ids & available_graph_ids)
    else:
        graph_ids = list(annotation_ids)
    
    _, _, test_ids = create_data_splits(graph_ids)
    print(f"  Test set size: {len(test_ids)}")
    
    # Create test dataset
    test_dataset = ProteinGODataset(
        graphs_dir=graphs_dir,
        annotation_parser=parser,
        graph_ids=test_ids
    )
    
    test_loader = TorchDataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    # Create model - detect architecture from checkpoint
    # Check if checkpoint has edge encoder (stable model)
    has_edge_encoder = any('edge_encoder' in k for k in checkpoint['model_state_dict'].keys())
    
    if has_edge_encoder and HAS_STABLE:
        print("  Using StableProteinGNN (detected edge encoder)")
        model = create_stable_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc
        )
        use_edge_features = True
    else:
        print("  Using standard model_v2")
        model = create_model(
            num_mf=num_mf,
            num_bp=num_bp,
            num_cc=num_cc
        )
        use_edge_features = False
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Generate predictions
    print("\nGenerating predictions...")
    
    all_preds_mf, all_preds_bp, all_preds_cc = [], [], []
    all_labels_mf, all_labels_bp, all_labels_cc = [], [], []
    graph_ids_list = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            batch = batch.to(device)
            
            edge_attr = getattr(batch, 'edge_attr', None)
            if edge_attr is not None and use_edge_features:
                edge_attr = edge_attr.to(device)
                mf_logits, bp_logits, cc_logits = model(
                    batch.x, batch.edge_index, batch.batch, edge_attr
                )
            else:
                mf_logits, bp_logits, cc_logits = model(
                    batch.x, batch.edge_index, batch.batch
                )
            
            all_preds_mf.append(torch.sigmoid(mf_logits).cpu().numpy())
            all_preds_bp.append(torch.sigmoid(bp_logits).cpu().numpy())
            all_preds_cc.append(torch.sigmoid(cc_logits).cpu().numpy())
            
            all_labels_mf.append(batch.y_mf.cpu().numpy())
            all_labels_bp.append(batch.y_bp.cpu().numpy())
            all_labels_cc.append(batch.y_cc.cpu().numpy())
            
            # Collect graph IDs
            if hasattr(batch, 'graph_id'):
                if isinstance(batch.graph_id, list):
                    graph_ids_list.extend(batch.graph_id)
                else:
                    graph_ids_list.append(batch.graph_id)
    
    # Concatenate predictions
    preds_mf = np.concatenate(all_preds_mf, axis=0)
    preds_bp = np.concatenate(all_preds_bp, axis=0)
    preds_cc = np.concatenate(all_preds_cc, axis=0)
    
    labels_mf = np.concatenate(all_labels_mf, axis=0)
    labels_bp = np.concatenate(all_labels_bp, axis=0)
    labels_cc = np.concatenate(all_labels_cc, axis=0)
    
    print(f"\nEvaluated {len(preds_mf)} samples")
    
    # Compute metrics
    print("\nComputing metrics...")
    results = {}
    
    results.update(compute_evaluation_metrics(labels_mf, preds_mf, 'mf'))
    results.update(compute_evaluation_metrics(labels_bp, preds_bp, 'bp'))
    results.update(compute_evaluation_metrics(labels_cc, preds_cc, 'cc'))
    
    # Combined metrics
    all_preds = np.concatenate([preds_mf, preds_bp, preds_cc], axis=1)
    all_labels = np.concatenate([labels_mf, labels_bp, labels_cc], axis=1)
    results.update(compute_evaluation_metrics(all_labels, all_preds, 'combined'))
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\n{'Ontology':<12} {'Fmax':>8} {'Thresh':>8} {'Prec':>8} {'Recall':>8} {'AUPRC':>8}")
    print("-"*60)
    for ont in ['mf', 'bp', 'cc', 'combined']:
        print(f"{ont.upper():<12} "
              f"{results[f'{ont}_fmax']:>8.4f} "
              f"{results[f'{ont}_fmax_thresh']:>8.2f} "
              f"{results[f'{ont}_fmax_precision']:>8.4f} "
              f"{results[f'{ont}_fmax_recall']:>8.4f} "
              f"{results.get(f'{ont}_micro_auprc', 0):>8.4f}")
    
    print(f"\n{'Metrics at different thresholds:'}")
    print(f"{'Threshold':<12} {'MF F1':>10} {'BP F1':>10} {'CC F1':>10}")
    print("-"*50)
    for thresh in [0.1, 0.2, 0.3, 0.5]:
        print(f"{thresh:<12} "
              f"{results[f'mf_f1@{thresh}']:>10.4f} "
              f"{results[f'bp_f1@{thresh}']:>10.4f} "
              f"{results[f'cc_f1@{thresh}']:>10.4f}")
    
    print(f"\nPrediction distribution:")
    for ont in ['mf', 'bp', 'cc']:
        print(f"  {ont.upper()}: mean={results[f'{ont}_pred_mean']:.4f}, "
              f"std={results[f'{ont}_pred_std']:.4f}, "
              f"max={results[f'{ont}_pred_max']:.4f}")
    
    # Save detailed results
    eval_results_file = output_path / 'evaluation_results.json'
    with open(eval_results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {eval_results_file}")
    
    # Save predictions with graph IDs for analysis
    predictions = {}
    for i, gid in enumerate(graph_ids_list[:len(preds_mf)]):
        predictions[gid] = {
            'mf_probs': preds_mf[i].tolist(),
            'bp_probs': preds_bp[i].tolist(),
            'cc_probs': preds_cc[i].tolist(),
            'mf_labels': labels_mf[i].tolist(),
            'bp_labels': labels_bp[i].tolist(),
            'cc_labels': labels_cc[i].tolist()
        }
    
    predictions_file = output_path / 'predictions.json'
    with open(predictions_file, 'w') as f:
        json.dump(predictions, f)
    print(f"Predictions saved to: {predictions_file}")
    
    # Generate human-readable report
    report_file = output_path / 'evaluation_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("PROTEIN FUNCTION PREDICTION - EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Test samples: {len(preds_mf)}\n")
        f.write(f"Classes: MF={num_mf}, BP={num_bp}, CC={num_cc}\n\n")
        
        f.write("SUMMARY METRICS\n")
        f.write("-"*60 + "\n")
        f.write(f"{'Ontology':<12} {'Fmax':>8} {'Thresh':>8} {'AUPRC':>8}\n")
        for ont in ['mf', 'bp', 'cc', 'combined']:
            f.write(f"{ont.upper():<12} "
                   f"{results[f'{ont}_fmax']:>8.4f} "
                   f"{results[f'{ont}_fmax_thresh']:>8.2f} "
                   f"{results.get(f'{ont}_micro_auprc', 0):>8.4f}\n")
        
        f.write("\n\nFull metrics saved to evaluation_results.json\n")
    
    print(f"Report saved to: {report_file}")
    
    return results


def run_full_pipeline(
    pdb_dir: str,
    annotation_file: str,
    output_base: str = 'output',
    target_subset_gb: float = 1.0,
    batch_size: int = 8,
    epochs: int = 100,
    use_lite: bool = False
):
    """Run the complete pipeline."""
    print("\n" + "="*60)
    print("PROTEIN FUNCTION PREDICTION PIPELINE")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Create output directories
    output_base = Path(output_base)
    pdb_subset_dir = output_base / 'pdbs_subset_3'
    graphs_dir = output_base / 'graphs_10gb'
    checkpoint_dir = output_base / 'checkpoints_10gb'
    
    pdb_subset_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    pipeline_start = time.time()
    
    # Step 1: Create PDB subset
    subset_manifest = pdb_subset_dir / 'subset_manifest.json'
    if not subset_manifest.exists():
        step_create_pdb_subset(
            pdb_dir=pdb_dir,
            annotation_file=annotation_file,
            output_dir=str(pdb_subset_dir),
            target_size_gb=target_subset_gb
        )
    else:
        print("\nPDB subset already exists, skipping creation")
    
    # Step 2: Convert subset PDBs to graphs
    if not list(graphs_dir.glob('graphs_batch_*.pt')):
        step_convert_graphs(str(pdb_subset_dir), str(graphs_dir))
    else:
        print("\nGraph files already exist, skipping conversion")
    
    # Step 3: Train
    best_checkpoint = checkpoint_dir / 'best.pt'
    if not best_checkpoint.exists():
        history, test_metrics = step_train(
            graphs_dir=str(graphs_dir),
            annotation_file=annotation_file,
            checkpoint_dir=str(checkpoint_dir),
            batch_size=batch_size,
            epochs=epochs,
            use_lite=use_lite
        )
    else:
        print("\nTrained model already exists, skipping training")
    
    # Step 4: Evaluate
    eval_results_file = output_base / 'evaluation_results.json'
    if not eval_results_file.exists():
        step_evaluate(
            graphs_dir=str(graphs_dir),
            annotation_file=annotation_file,
            checkpoint_path=str(best_checkpoint),
            output_dir=str(output_base),
            batch_size=batch_size
        )
    else:
        print("\nEvaluation already exists, skipping")
    
    total_time = time.time() - pipeline_start
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Output directory: {output_base}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description='Protein Function Prediction Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run entire pipeline
    python run_pipeline.py --pdb-dir pdbs --step all
    
    # Only convert PDB to graphs
    python run_pipeline.py --pdb-dir pdbs --step graphs
    
    # Only create subset (requires graphs)
    python run_pipeline.py --step subset --graphs-dir output/graphs_v2
    
    # Only train (requires subset)
    python run_pipeline.py --step train --graphs-dir output/subset
    
    # Resume training
    python run_pipeline.py --step train --resume output/checkpoints/latest.pt
        """
    )
    
    parser.add_argument(
        '--step',
        type=str,
        choices=['all', 'graphs', 'subset', 'train', 'evaluate', 'check'],
        default='all',
        help='Pipeline step to run'
    )
    
    parser.add_argument(
        '--pdb-dir',
        type=str,
        default='pdbs',
        help='Directory containing PDB files'
    )
    
    parser.add_argument(
        '--annotation-file',
        type=str,
        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
        help='Path to GO annotation TSV file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Base output directory'
    )
    
    parser.add_argument(
        '--graphs-dir',
        type=str,
        default=None,
        help='Directory with preprocessed graphs (for subset/train steps)'
    )
    
    parser.add_argument(
        '--subset-size',
        type=float,
        default=1.0,
        help='Target subset size in GB'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Training batch size'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--lite',
        action='store_true',
        help='Use lightweight model'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume training from checkpoint'
    )
    
    args = parser.parse_args()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check CUDA
    check_cuda()
    
    # Run appropriate step
    if args.step == 'check':
        print("\nDependency and CUDA check completed!")
        return
    
    if args.step == 'all':
        run_full_pipeline(
            pdb_dir=args.pdb_dir,
            annotation_file=args.annotation_file,
            output_base=args.output_dir,
            target_subset_gb=args.subset_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            use_lite=args.lite
        )
    
    elif args.step == 'subset':
        # Create PDB subset first
        pdb_subset_dir = f"{args.output_dir}/pdbs_subset_3"
        step_create_pdb_subset(
            pdb_dir=args.pdb_dir,
            annotation_file=args.annotation_file,
            output_dir=pdb_subset_dir,
            target_size_gb=args.subset_size
        )
    
    elif args.step == 'graphs':
        # Convert PDBs to graphs (from subset dir if exists, else from pdb_dir)
        pdb_subset_dir = f"{args.output_dir}/pdbs_subset_3"
        source_dir = pdb_subset_dir if Path(pdb_subset_dir).exists() else args.pdb_dir
        graphs_dir = args.graphs_dir or f"{args.output_dir}/graphs_10gb"
        step_convert_graphs(source_dir, graphs_dir)
    
    elif args.step == 'train':
        graphs_dir = args.graphs_dir or f"{args.output_dir}/graphs_10gb"
        checkpoint_dir = f"{args.output_dir}/checkpoints_10gb"
        step_train(
            graphs_dir=graphs_dir,
            annotation_file=args.annotation_file,
            checkpoint_dir=checkpoint_dir,
            batch_size=args.batch_size,
            epochs=args.epochs,
            use_lite=args.lite,
            resume_from=args.resume
        )
    
    elif args.step == 'evaluate':
        graphs_dir = args.graphs_dir or f"{args.output_dir}/graphs_10gb"
        checkpoint_path = f"{args.output_dir}/checkpoints_10gb/best.pt"
        step_evaluate(
            graphs_dir=graphs_dir,
            annotation_file=args.annotation_file,
            checkpoint_path=checkpoint_path,
            output_dir=args.output_dir,
            batch_size=args.batch_size
        )


if __name__ == '__main__':
    main()
