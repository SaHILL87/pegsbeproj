# V6 Experiment: Learning Residue Embeddings from Scratch

## Overview

V6 explores an alternative approach to improving node feature representation: **learning amino acid embeddings from scratch** during GNN training, without relying on any pretrained protein language models.

### Position in the Experiment Series

| Version          | Node Features    | Source       | Performance          |
| ---------------- | ---------------- | ------------ | -------------------- |
| v2 (baseline)    | One-hot (20-dim) | Fixed        | MF ~0.36             |
| v5 (upper bound) | ESM-2 (1280-dim) | Pretrained   | Significantly higher |
| **v6 (this)**    | Learned (64-dim) | From scratch | TBD                  |

## Motivation

While v5 demonstrated that rich residue representations significantly improve performance, it relies on external pretrained models (ESM-2). This raises questions:

1. **Originality**: Is the model truly learning from our data, or just leveraging ESM's knowledge?
2. **Dependency**: Can we achieve good results without external dependencies?
3. **Interpretability**: Can we understand what the model learns about amino acids?

V6 addresses these by learning embeddings from scratch using only:

- Structure graphs
- GO term supervision
- No external knowledge

## Method

### Architecture Change

**v2 (Baseline):**

```
One-Hot (20-dim)
    ↓
Linear(20, 128) + BatchNorm + ReLU + Dropout
    ↓
[GINEConv × 3]
    ↓
Predictions
```

**v6 (Learnable Embeddings):**

```
AA Index (0-19)
    ↓
nn.Embedding(20, embed_dim)  ← Trainable lookup table
    ↓
Dropout(0.1)                  ← Embedding regularization
    ↓
Linear(embed_dim, 128)        ← Project to hidden dim
    ↓
BatchNorm + ReLU
    ↓
[GINEConv × 3]                ← UNCHANGED
    ↓
Predictions                   ← UNCHANGED
```

### Key Design Decisions

1. **Embedding Dimension**: Default 64 (ablation tests 32, 64, 128)
   - Smaller than ESM-2 (1280) but richer than one-hot (20)
   - Learnable, not fixed

2. **Initialization**: Normal distribution with small std (0.1)
   - Starts with centered, small values
   - No pretrained knowledge

3. **Regularization**:
   - Embedding dropout (default 0.1)
   - L2 via weight decay (same as v2)
   - Optional explicit embedding L2 penalty

4. **Projection Layer**: Single linear layer (as per spec)
   - No MLP stacks before GNN
   - Maintains simplicity

## What Remains UNCHANGED

Following the v6 specification, these components are identical to v2:

| Component        | Setting                            |
| ---------------- | ---------------------------------- |
| Graph topology   | Structure-derived, sparse          |
| GNN architecture | 3× GINEConv with residuals         |
| Hidden dimension | 128                                |
| Edge features    | Distance-based (RBF encoding)      |
| Prediction heads | 2-layer MLPs per ontology          |
| Loss function    | BCEWithLogitsLoss                  |
| Optimizer        | AdamW (lr=0.001, wd=0.01)          |
| Scheduler        | ReduceLROnPlateau                  |
| Batch size       | 4 (effective 32 with accumulation) |
| Early stopping   | Patience 10                        |

## Expected Outcomes

### Optimistic Scenario

- Learned embeddings capture amino acid properties
- Performance improves modestly over one-hot
- Embeddings show interpretable clustering (hydrophobic, charged, etc.)

### Pessimistic Scenario

- Embeddings collapse or overfit
- Performance similar to or worse than one-hot
- Limited training signal from sparse GO labels

### Realistic Expectation

- Small improvement possible, but likely less than v5
- Embeddings may be useful for interpretability
- Validates that representation matters

## Files

```
model_v6.py         # Model with learnable embeddings
train_v6.py         # Training script (identical protocol to v2)
run_pipeline_v6.py  # Pipeline orchestrator
```

## Usage

### Basic Training

```bash
python run_pipeline_v6.py --all
```

### Custom Embedding Dimension

```bash
python train_v6.py --embed-dim 32 --embed-dropout 0.15
```

### Ablation Study

```bash
python run_pipeline_v6.py --ablation
```

### Compare with Baseline

```bash
python train_v6.py --compare
```

## Output Structure

```
output_v6/
├── checkpoints/
│   ├── best.pt              # Best model checkpoint
│   ├── latest.pt            # Latest checkpoint
│   ├── history.json         # Training history
│   ├── test_results.json    # Test evaluation
│   └── learned_embeddings.pt # Saved embedding matrix
├── logs/
│   └── train_v6_*.txt       # Training logs
├── v6_comparison_report.json # Comparison with v2
├── pipeline_log.json         # Pipeline execution log
└── V6_EXPERIMENT_REPORT.md   # Auto-generated report
```

## Embedding Analysis

After training, the learned embeddings can be analyzed:

```python
import torch

# Load embeddings
data = torch.load('output_v6/checkpoints/learned_embeddings.pt')
embeddings = data['embeddings']  # [20, embed_dim]
amino_acids = data['amino_acids']  # ['ALA', 'CYS', ...]
analysis = data['analysis']  # Statistics and similarity info

# Most similar amino acid pair
print(analysis['most_similar_pair'])

# Average similarity (collapse indicator)
print(analysis['avg_similarity'])
```

### Expected Embedding Patterns

If training is successful, we might observe:

- **Hydrophobic clustering**: ALA, VAL, LEU, ILE, MET, PHE
- **Charged separation**: LYS, ARG vs ASP, GLU
- **Size gradients**: GLY (smallest) vs TRP (largest)

## Success Criteria

| Metric                    | Threshold           | Interpretation    |
| ------------------------- | ------------------- | ----------------- |
| MF Fmax improvement       | >1%                 | Worth considering |
| Combined Fmax improvement | >0.5%               | Meaningful gain   |
| Embedding collapse        | avg_sim < 0.7       | Healthy learning  |
| Training convergence      | val_loss decreasing | Learning signal   |

## Comparison Framework

### vs v2 (One-Hot)

- Same data, same GNN, different input representation
- Tests if learnable embeddings add value

### vs v5 (Pretrained ESM-2)

- v5: External knowledge, 1280-dim
- v6: No external knowledge, 64-dim
- Tests if pretrained knowledge is essential

## Limitations

1. **Limited training data**: Embeddings learned from ~1000s of proteins
2. **No evolutionary signal**: Unlike ESM, no access to sequence families
3. **Task-specific**: Embeddings optimized for GO prediction only
4. **Potential overfitting**: 20 embeddings learned from limited examples

## References

- Word2Vec: Distributed Representations of Words (Mikolov et al., 2013)
- GIN: How Powerful are Graph Neural Networks? (Xu et al., 2019)
- ESM: Biological Structure and Function Emerge from Scaling (Lin et al., 2022)

## Conclusion

V6 represents a principled exploration of from-scratch representation learning for structure-based protein function prediction. Even if it doesn't match v5's performance, it provides:

1. A **self-contained** baseline (no external dependencies)
2. **Interpretable** learned representations
3. A **fair** comparison point for evaluating pretrained embeddings
