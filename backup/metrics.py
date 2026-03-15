"""
Evaluation Metrics for GO Term Prediction

Implements:
- Micro-AUPRC (Area Under Precision-Recall Curve): 
  Aggregates predictions across all samples and classes
  Good for imbalanced multi-label classification

- Fmax (Maximum F1 score):
  Maximum protein-centric F1 across all thresholds
  Standard metric in CAFA challenges

Both metrics are computed per ontology (MF, BP, CC).
"""

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, auc, average_precision_score
from typing import Dict, List, Tuple


def compute_micro_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute micro-averaged Area Under Precision-Recall Curve.
    
    Micro-averaging: Pool all predictions together, then compute PR curve.
    This gives equal weight to each sample-class pair.
    
    Args:
        y_true: Ground truth binary labels [num_samples, num_classes]
        y_score: Predicted probabilities [num_samples, num_classes]
        
    Returns:
        Micro-AUPRC score
    """
    # Flatten to treat all predictions equally
    y_true_flat = y_true.ravel()
    y_score_flat = y_score.ravel()
    
    # Only compute if there are positive samples
    if y_true_flat.sum() == 0:
        return 0.0
    
    # Compute precision-recall curve
    precision, recall, _ = precision_recall_curve(y_true_flat, y_score_flat)
    
    # Compute AUC
    auprc = auc(recall, precision)
    
    return auprc


def compute_fmax(y_true: np.ndarray, y_score: np.ndarray, num_thresholds: int = 100) -> Tuple[float, float]:
    """
    Compute Fmax (maximum F1 score across thresholds).
    
    This is the protein-centric evaluation used in CAFA challenges.
    For each threshold, compute precision and recall per protein, then average.
    
    Args:
        y_true: Ground truth binary labels [num_samples, num_classes]
        y_score: Predicted probabilities [num_samples, num_classes]
        num_thresholds: Number of thresholds to evaluate
        
    Returns:
        fmax: Maximum F1 score
        best_threshold: Threshold that achieves Fmax
    """
    thresholds = np.linspace(0.01, 0.99, num_thresholds)
    
    best_f1 = 0.0
    best_threshold = 0.5
    
    for threshold in thresholds:
        # Binary predictions at this threshold
        y_pred = (y_score >= threshold).astype(int)
        
        # Compute per-protein precision and recall
        precisions = []
        recalls = []
        
        for i in range(len(y_true)):
            # True positives, false positives, false negatives for this protein
            tp = np.sum((y_pred[i] == 1) & (y_true[i] == 1))
            fp = np.sum((y_pred[i] == 1) & (y_true[i] == 0))
            fn = np.sum((y_pred[i] == 0) & (y_true[i] == 1))
            
            # Precision: TP / (TP + FP)
            if tp + fp > 0:
                precisions.append(tp / (tp + fp))
            
            # Recall: TP / (TP + FN)
            if tp + fn > 0:
                recalls.append(tp / (tp + fn))
        
        # Average precision and recall
        if len(precisions) > 0 and len(recalls) > 0:
            avg_precision = np.mean(precisions)
            avg_recall = np.mean(recalls)
            
            # F1 score
            if avg_precision + avg_recall > 0:
                f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
    
    return best_f1, best_threshold


def compute_smin(y_true: np.ndarray, y_score: np.ndarray, ic: np.ndarray = None) -> float:
    """
    Compute Smin (minimum semantic distance).
    
    This metric considers the information content of GO terms.
    Lower is better.
    
    Note: Simplified version without actual IC values.
    
    Args:
        y_true: Ground truth binary labels
        y_score: Predicted probabilities
        ic: Information content for each GO term (optional)
        
    Returns:
        Smin score
    """
    if ic is None:
        ic = np.ones(y_true.shape[1])
    
    # Placeholder - full implementation requires GO hierarchy and IC values
    return 0.0


class MetricsTracker:
    """
    Track and compute metrics during training/evaluation.
    
    Accumulates predictions and ground truth labels across batches,
    then computes final metrics at the end of an epoch.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset accumulated predictions."""
        self.mf_preds = []
        self.mf_labels = []
        self.bp_preds = []
        self.bp_labels = []
        self.cc_preds = []
        self.cc_labels = []
    
    def update(
        self,
        mf_logits: torch.Tensor,
        bp_logits: torch.Tensor,
        cc_logits: torch.Tensor,
        mf_labels: torch.Tensor,
        bp_labels: torch.Tensor,
        cc_labels: torch.Tensor
    ):
        """
        Update with batch predictions.
        
        Args:
            mf_logits, bp_logits, cc_logits: Model outputs (logits)
            mf_labels, bp_labels, cc_labels: Ground truth (binary)
        """
        # Convert logits to probabilities
        mf_probs = torch.sigmoid(mf_logits).detach().cpu().numpy()
        bp_probs = torch.sigmoid(bp_logits).detach().cpu().numpy()
        cc_probs = torch.sigmoid(cc_logits).detach().cpu().numpy()
        
        # Store predictions and labels
        self.mf_preds.append(mf_probs)
        self.mf_labels.append(mf_labels.detach().cpu().numpy())
        
        self.bp_preds.append(bp_probs)
        self.bp_labels.append(bp_labels.detach().cpu().numpy())
        
        self.cc_preds.append(cc_probs)
        self.cc_labels.append(cc_labels.detach().cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics for accumulated predictions.
        
        Returns:
            Dictionary with metrics for each ontology
        """
        # Concatenate all batches
        mf_preds = np.concatenate(self.mf_preds, axis=0)
        mf_labels = np.concatenate(self.mf_labels, axis=0)
        
        bp_preds = np.concatenate(self.bp_preds, axis=0)
        bp_labels = np.concatenate(self.bp_labels, axis=0)
        
        cc_preds = np.concatenate(self.cc_preds, axis=0)
        cc_labels = np.concatenate(self.cc_labels, axis=0)
        
        metrics = {}
        
        # MF metrics
        if mf_labels.sum() > 0:
            metrics['mf_auprc'] = compute_micro_auprc(mf_labels, mf_preds)
            metrics['mf_fmax'], metrics['mf_threshold'] = compute_fmax(mf_labels, mf_preds)
        else:
            metrics['mf_auprc'] = 0.0
            metrics['mf_fmax'] = 0.0
            metrics['mf_threshold'] = 0.5
        
        # BP metrics
        if bp_labels.sum() > 0:
            metrics['bp_auprc'] = compute_micro_auprc(bp_labels, bp_preds)
            metrics['bp_fmax'], metrics['bp_threshold'] = compute_fmax(bp_labels, bp_preds)
        else:
            metrics['bp_auprc'] = 0.0
            metrics['bp_fmax'] = 0.0
            metrics['bp_threshold'] = 0.5
        
        # CC metrics
        if cc_labels.sum() > 0:
            metrics['cc_auprc'] = compute_micro_auprc(cc_labels, cc_preds)
            metrics['cc_fmax'], metrics['cc_threshold'] = compute_fmax(cc_labels, cc_preds)
        else:
            metrics['cc_auprc'] = 0.0
            metrics['cc_fmax'] = 0.0
            metrics['cc_threshold'] = 0.5
        
        # Average metrics
        metrics['avg_auprc'] = (metrics['mf_auprc'] + metrics['bp_auprc'] + metrics['cc_auprc']) / 3
        metrics['avg_fmax'] = (metrics['mf_fmax'] + metrics['bp_fmax'] + metrics['cc_fmax']) / 3
        
        return metrics


if __name__ == '__main__':
    # Test metrics with dummy data
    np.random.seed(42)
    
    num_samples = 100
    num_classes = 50
    
    # Create dummy predictions and labels
    y_true = (np.random.rand(num_samples, num_classes) > 0.9).astype(int)
    y_score = np.random.rand(num_samples, num_classes)
    
    # Test micro-AUPRC
    auprc = compute_micro_auprc(y_true, y_score)
    print(f"Micro-AUPRC: {auprc:.4f}")
    
    # Test Fmax
    fmax, threshold = compute_fmax(y_true, y_score)
    print(f"Fmax: {fmax:.4f} at threshold {threshold:.2f}")
    
    # Test MetricsTracker
    tracker = MetricsTracker()
    
    # Simulate multiple batches
    for i in range(5):
        batch_size = 20
        mf_logits = torch.randn(batch_size, 50)
        bp_logits = torch.randn(batch_size, 100)
        cc_logits = torch.randn(batch_size, 30)
        
        mf_labels = torch.randint(0, 2, (batch_size, 50)).float()
        bp_labels = torch.randint(0, 2, (batch_size, 100)).float()
        cc_labels = torch.randint(0, 2, (batch_size, 30)).float()
        
        tracker.update(mf_logits, bp_logits, cc_logits, mf_labels, bp_labels, cc_labels)
    
    metrics = tracker.compute()
    print(f"\nMetrics from tracker:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
