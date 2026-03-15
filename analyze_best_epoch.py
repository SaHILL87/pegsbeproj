"""
Find the epoch with best average Fmax from training history.
This identifies which checkpoint should be used as the "true best" model.
"""

import json
import numpy as np
from pathlib import Path

def analyze_history(history_path: Path):
    """Analyze training history to find best epoch by Fmax."""
    with open(history_path) as f:
        history = json.load(f)
    
    val_metrics = history['val_metrics']
    val_losses = history['val_loss']
    
    print(f"\n{'='*70}")
    print(f"Analyzing: {history_path}")
    print(f"{'='*70}\n")
    
    # Calculate average Fmax per epoch
    best_fmax_avg = 0.0
    best_epoch = 0
    
    results = []
    for epoch, metrics in enumerate(val_metrics, start=1):
        mf_fmax = float(metrics['mf']['fmax'])
        bp_fmax = float(metrics['bp']['fmax'])
        cc_fmax = float(metrics['cc']['fmax'])
        avg_fmax = (mf_fmax + bp_fmax + cc_fmax) / 3.0
        
        val_loss = val_losses[epoch - 1]
        
        results.append({
            'epoch': epoch,
            'mf_fmax': mf_fmax,
            'bp_fmax': bp_fmax,
            'cc_fmax': cc_fmax,
            'avg_fmax': avg_fmax,
            'val_loss': val_loss
        })
        
        if avg_fmax > best_fmax_avg:
            best_fmax_avg = avg_fmax
            best_epoch = epoch
    
    # Find best by val_loss (current criterion)
    best_loss_epoch = min(results, key=lambda x: x['val_loss'])
    
    # Find best by avg_fmax (proposed criterion)
    best_fmax_epoch = max(results, key=lambda x: x['avg_fmax'])
    
    print("=" * 70)
    print("CURRENT BEST (by val_loss)")
    print("=" * 70)
    print(f"Epoch: {best_loss_epoch['epoch']}")
    print(f"Val Loss: {best_loss_epoch['val_loss']:.4f}")
    print(f"MF Fmax:  {best_loss_epoch['mf_fmax']:.4f}")
    print(f"BP Fmax:  {best_loss_epoch['bp_fmax']:.4f}")
    print(f"CC Fmax:  {best_loss_epoch['cc_fmax']:.4f}")
    print(f"Avg Fmax: {best_loss_epoch['avg_fmax']:.4f}")
    
    print("\n" + "=" * 70)
    print("TRUE BEST (by average Fmax)")
    print("=" * 70)
    print(f"Epoch: {best_fmax_epoch['epoch']}")
    print(f"Val Loss: {best_fmax_epoch['val_loss']:.4f}")
    print(f"MF Fmax:  {best_fmax_epoch['mf_fmax']:.4f}")
    print(f"BP Fmax:  {best_fmax_epoch['bp_fmax']:.4f}")
    print(f"CC Fmax:  {best_fmax_epoch['cc_fmax']:.4f}")
    print(f"Avg Fmax: {best_fmax_epoch['avg_fmax']:.4f}")
    
    if best_loss_epoch['epoch'] != best_fmax_epoch['epoch']:
        improvement = (best_fmax_epoch['avg_fmax'] - best_loss_epoch['avg_fmax']) * 100
        print(f"\n⚠️  DIFFERENCE: Selecting by Fmax improves by {improvement:.2f}% absolute")
        print(f"   You should use epoch {best_fmax_epoch['epoch']} instead of {best_loss_epoch['epoch']}")
    else:
        print("\n✓ Both criteria agree - current best.pt is optimal!")
    
    # Show top 5 epochs by Fmax
    print("\n" + "=" * 70)
    print("TOP 5 EPOCHS BY AVERAGE FMAX")
    print("=" * 70)
    print(f"{'Epoch':<8} {'Avg Fmax':<12} {'MF':<10} {'BP':<10} {'CC':<10} {'Val Loss':<10}")
    print("-" * 70)
    
    top5 = sorted(results, key=lambda x: x['avg_fmax'], reverse=True)[:5]
    for r in top5:
        print(f"{r['epoch']:<8} {r['avg_fmax']:<12.4f} {r['mf_fmax']:<10.4f} "
              f"{r['bp_fmax']:<10.4f} {r['cc_fmax']:<10.4f} {r['val_loss']:<10.4f}")
    
    print("\n")
    return best_fmax_epoch['epoch'], best_loss_epoch['epoch']


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        history_path = Path(sys.argv[1])
    else:
        # Default to v8 run
        history_path = Path('output_all/checkpoints_1/history.json')
    
    if not history_path.exists():
        print(f"Error: {history_path} not found")
        sys.exit(1)
    
    best_fmax_epoch, best_loss_epoch = analyze_history(history_path)
    
    print("\nRECOMMENDATIONS:")
    print("=" * 70)
    if best_fmax_epoch != best_loss_epoch:
        print(f"1. The checkpoint at epoch {best_fmax_epoch} should be your 'best.pt'")
        print(f"2. Unfortunately, only epochs with best val_loss were saved")
        print(f"3. OPTIONS:")
        print(f"   a) Use current best.pt (epoch {best_loss_epoch}) - still excellent")
        print(f"   b) Resume training with corrected metric to find new optimum")
    else:
        print("✓ Your current best.pt is already optimal by both criteria!")
        print("  You can use it as-is or continue training for more epochs.")
