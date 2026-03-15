"""
Training Script for ProteinGNN GO Term Prediction

Complete training pipeline including:
- Data loading with train/val/test splits
- Model initialization with class weights for imbalanced labels
- Training loop with BCEWithLogitsLoss
- Validation loop with early stopping
- Test evaluation with micro-AUPRC and Fmax
- Model checkpointing and logging

Usage:
    python train.py --graphs_dir graphs --annotation_file annotations/nrPDB-GO_2019.06.18_annot.tsv
"""

import os
import argparse
import time
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from tqdm import tqdm

from dataset import ProteinGODataset, get_dataloaders
from model import ProteinGNN, count_parameters
from metrics import MetricsTracker


def train_epoch(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    criterion_mf: nn.Module,
    criterion_bp: nn.Module,
    criterion_cc: nn.Module,
    device: torch.device,
    metrics_tracker: MetricsTracker
) -> dict:
    """
    Train for one epoch.
    
    Args:
        model: ProteinGNN model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion_mf/bp/cc: Loss functions with class weights
        device: Training device
        metrics_tracker: For accumulating predictions
        
    Returns:
        Dictionary with training metrics
    """
    model.train()
    metrics_tracker.reset()
    
    total_loss = 0.0
    mf_loss_sum = 0.0
    bp_loss_sum = 0.0
    cc_loss_sum = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for batch in pbar:
        batch = batch.to(device)
        
        # Forward pass
        mf_logits, bp_logits, cc_logits, _ = model(
            batch.x, batch.edge_index, batch.batch, 
            batch.edge_attr if hasattr(batch, 'edge_attr') else None
        )
        
        # Compute losses for each ontology
        loss_mf = criterion_mf(mf_logits, batch.y_mf)
        loss_bp = criterion_bp(bp_logits, batch.y_bp)
        loss_cc = criterion_cc(cc_logits, batch.y_cc)
        
        # Combined loss (equal weighting)
        loss = loss_mf + loss_bp + loss_cc
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Track metrics
        metrics_tracker.update(
            mf_logits, bp_logits, cc_logits,
            batch.y_mf, batch.y_bp, batch.y_cc
        )
        
        # Accumulate losses
        total_loss += loss.item()
        mf_loss_sum += loss_mf.item()
        bp_loss_sum += loss_bp.item()
        cc_loss_sum += loss_cc.item()
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'mf': f'{loss_mf.item():.4f}',
            'bp': f'{loss_bp.item():.4f}',
            'cc': f'{loss_cc.item():.4f}'
        })
    
    # Compute epoch metrics
    metrics = metrics_tracker.compute()
    metrics['loss'] = total_loss / num_batches
    metrics['mf_loss'] = mf_loss_sum / num_batches
    metrics['bp_loss'] = bp_loss_sum / num_batches
    metrics['cc_loss'] = cc_loss_sum / num_batches
    
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader,
    criterion_mf: nn.Module,
    criterion_bp: nn.Module,
    criterion_cc: nn.Module,
    device: torch.device,
    metrics_tracker: MetricsTracker,
    desc: str = "Evaluating"
) -> dict:
    """
    Evaluate model on validation or test set.
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    metrics_tracker.reset()
    
    total_loss = 0.0
    mf_loss_sum = 0.0
    bp_loss_sum = 0.0
    cc_loss_sum = 0.0
    num_batches = 0
    
    pbar = tqdm(data_loader, desc=desc, leave=False)
    
    for batch in pbar:
        batch = batch.to(device)
        
        # Forward pass
        mf_logits, bp_logits, cc_logits, _ = model(
            batch.x, batch.edge_index, batch.batch,
            batch.edge_attr if hasattr(batch, 'edge_attr') else None
        )
        
        # Compute losses
        loss_mf = criterion_mf(mf_logits, batch.y_mf)
        loss_bp = criterion_bp(bp_logits, batch.y_bp)
        loss_cc = criterion_cc(cc_logits, batch.y_cc)
        
        loss = loss_mf + loss_bp + loss_cc
        
        # Track metrics
        metrics_tracker.update(
            mf_logits, bp_logits, cc_logits,
            batch.y_mf, batch.y_bp, batch.y_cc
        )
        
        # Accumulate losses
        total_loss += loss.item()
        mf_loss_sum += loss_mf.item()
        bp_loss_sum += loss_bp.item()
        cc_loss_sum += loss_cc.item()
        num_batches += 1
    
    # Compute metrics
    metrics = metrics_tracker.compute()
    metrics['loss'] = total_loss / num_batches
    metrics['mf_loss'] = mf_loss_sum / num_batches
    metrics['bp_loss'] = bp_loss_sum / num_batches
    metrics['cc_loss'] = cc_loss_sum / num_batches
    
    return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    metrics: dict,
    filepath: str
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    filepath: str
) -> int:
    """Load model checkpoint. Returns starting epoch."""
    checkpoint = torch.load(filepath, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'] + 1


def main(args):
    """Main training function."""
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save args
    with open(os.path.join(output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print("=" * 70)
    print("ProteinGNN Training for GO Term Prediction")
    print("=" * 70)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    print(f"\nLoading data...")
    train_loader, val_loader, test_loader, train_dataset = get_dataloaders(
        graphs_dir=args.graphs_dir,
        annotation_file=args.annotation_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed
    )
    
    # Get number of classes
    num_mf = train_dataset.num_mf
    num_bp = train_dataset.num_bp
    num_cc = train_dataset.num_cc
    
    print(f"\nClass counts: MF={num_mf}, BP={num_bp}, CC={num_cc}")
    
    # Compute class weights for handling label imbalance
    print("Computing class weights...")
    mf_weights, bp_weights, cc_weights = train_dataset.compute_class_weights()
    
    # Clip extreme weights to prevent numerical instability
    max_weight = 100.0
    mf_weights = torch.clamp(mf_weights, max=max_weight).to(device)
    bp_weights = torch.clamp(bp_weights, max=max_weight).to(device)
    cc_weights = torch.clamp(cc_weights, max=max_weight).to(device)
    
    # Initialize model
    print("\nInitializing model...")
    model = ProteinGNN(
        input_dim=20,
        hidden_dim=args.hidden_dim,
        num_mf_classes=num_mf,
        num_bp_classes=num_bp,
        num_cc_classes=num_cc,
        num_gat_heads=args.gat_heads,
        dropout=args.dropout
    ).to(device)
    
    print(f"Trainable parameters: {count_parameters(model):,}")
    
    # Loss functions with class weights
    # BCEWithLogitsLoss combines sigmoid + BCE for numerical stability
    criterion_mf = nn.BCEWithLogitsLoss(pos_weight=mf_weights)
    criterion_bp = nn.BCEWithLogitsLoss(pos_weight=bp_weights)
    criterion_cc = nn.BCEWithLogitsLoss(pos_weight=cc_weights)
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',  # Maximize avg_fmax
        factor=0.5,
        patience=args.scheduler_patience,
        verbose=True
    )
    
    # Metrics tracker
    metrics_tracker = MetricsTracker()
    
    # Training history
    history = {
        'train': [],
        'val': []
    }
    
    # Early stopping
    best_val_fmax = 0.0
    patience_counter = 0
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print("-" * 70)
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer,
            criterion_mf, criterion_bp, criterion_cc,
            device, metrics_tracker
        )
        history['train'].append(train_metrics)
        
        # Validate
        val_metrics = evaluate(
            model, val_loader,
            criterion_mf, criterion_bp, criterion_cc,
            device, metrics_tracker, desc="Validation"
        )
        history['val'].append(val_metrics)
        
        epoch_time = time.time() - epoch_start
        
        # Update scheduler
        scheduler.step(val_metrics['avg_fmax'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train - Loss: {train_metrics['loss']:.4f} | "
              f"Avg AUPRC: {train_metrics['avg_auprc']:.4f} | "
              f"Avg Fmax: {train_metrics['avg_fmax']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f} | "
              f"Avg AUPRC: {val_metrics['avg_auprc']:.4f} | "
              f"Avg Fmax: {val_metrics['avg_fmax']:.4f}")
        print(f"  Val   - MF Fmax: {val_metrics['mf_fmax']:.4f} | "
              f"BP Fmax: {val_metrics['bp_fmax']:.4f} | "
              f"CC Fmax: {val_metrics['cc_fmax']:.4f}")
        
        # Check for improvement
        if val_metrics['avg_fmax'] > best_val_fmax:
            best_val_fmax = val_metrics['avg_fmax']
            patience_counter = 0
            
            # Save best model
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(output_dir, 'best_model.pt')
            )
            print(f"  *** New best model saved (Fmax: {best_val_fmax:.4f}) ***")
        else:
            patience_counter += 1
        
        # Save latest checkpoint
        save_checkpoint(
            model, optimizer, epoch, val_metrics,
            os.path.join(output_dir, 'latest_model.pt')
        )
        
        # Early stopping
        if patience_counter >= args.early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    # Save training history
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    # Final evaluation on test set
    print("\n" + "=" * 70)
    print("Final Evaluation on Test Set")
    print("=" * 70)
    
    # Load best model
    best_checkpoint = torch.load(os.path.join(output_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    
    test_metrics = evaluate(
        model, test_loader,
        criterion_mf, criterion_bp, criterion_cc,
        device, metrics_tracker, desc="Testing"
    )
    
    print(f"\nTest Results:")
    print(f"  Overall:")
    print(f"    Avg AUPRC: {test_metrics['avg_auprc']:.4f}")
    print(f"    Avg Fmax:  {test_metrics['avg_fmax']:.4f}")
    print(f"\n  Molecular Function (MF):")
    print(f"    AUPRC: {test_metrics['mf_auprc']:.4f}")
    print(f"    Fmax:  {test_metrics['mf_fmax']:.4f} (threshold: {test_metrics['mf_threshold']:.2f})")
    print(f"\n  Biological Process (BP):")
    print(f"    AUPRC: {test_metrics['bp_auprc']:.4f}")
    print(f"    Fmax:  {test_metrics['bp_fmax']:.4f} (threshold: {test_metrics['bp_threshold']:.2f})")
    print(f"\n  Cellular Component (CC):")
    print(f"    AUPRC: {test_metrics['cc_auprc']:.4f}")
    print(f"    Fmax:  {test_metrics['cc_fmax']:.4f} (threshold: {test_metrics['cc_threshold']:.2f})")
    
    # Save test results
    with open(os.path.join(output_dir, 'test_results.json'), 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ProteinGNN for GO term prediction')
    
    # Data arguments
    parser.add_argument('--graphs_dir', type=str, default='graphs',
                        help='Directory containing graph .pt files')
    parser.add_argument('--annotation_file', type=str, 
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='Path to GO annotation TSV file')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints and logs')
    
    # Model arguments
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension for GNN layers')
    parser.add_argument('--gat_heads', type=int, default=4,
                        help='Number of attention heads for GAT layer')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout probability')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for regularization')
    parser.add_argument('--scheduler_patience', type=int, default=5,
                        help='Patience for learning rate scheduler')
    parser.add_argument('--early_stopping_patience', type=int, default=15,
                        help='Patience for early stopping')
    
    # Other arguments
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    main(args)
