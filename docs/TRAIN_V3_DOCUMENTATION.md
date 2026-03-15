# Training Pipeline v3 - Enhanced Documentation

## Overview

`train_v3.py` implements **enhanced training techniques** designed to improve accuracy across all three GO ontologies through:
1. Ontology-aware loss weighting
2. Asymmetric Loss (ASL) for class imbalance
3. Class-prior bias initialization

**Status:** ⚠️ **Experimental** - Initial results show different performance characteristics compared to baseline.

## Architecture

### Model: StableProteinGNN (Same as v2)
- **Type:** GINEConv (Graph Isomorphism Network with Edge features)
- **Input:** 20-dimensional one-hot amino acid features
- **Hidden Dimension:** 128
- **Number of Layers:** 3
- **Edge Features:** Distance-based (RBF encoded)
- **Pooling:** Global mean pooling
- **Output Heads:** Separate heads for MF, BP, CC

**Note:** Architecture is **identical to v2** - only loss functions and training techniques differ.

## Key Enhancements Over v2

### 1. Ontology-Aware Loss Weighting

**Motivation:** Prevent BP (1941 classes) from dominating the loss signal.

**Implementation:**
```python
# v2: Equal weighting
loss = (loss_mf + loss_bp + loss_cc) / 3

# v3: Weighted combination
loss = 1.0 * loss_mf + 0.7 * loss_cc + 0.5 * loss_bp
```

**Weights Rationale:**
- **MF = 1.0:** Full weight (487 classes, important functional information)
- **CC = 0.7:** Moderate weight (320 classes, structural context)
- **BP = 0.5:** Reduced weight (1941 classes, prevent dominance)

### 2. Asymmetric Loss (ASL)

**Paper:** "Asymmetric Loss For Multi-Label Classification" (ICCV 2021)

**Conservative Settings:**
```python
gamma_pos = 0.0   # No extra focus on hard positives
gamma_neg = 2.0   # Moderate down-weighting of easy negatives
clip = 0.05       # Small probability margin
```

**How It Works:**
- Down-weights easy negative examples (common non-labels)
- Maintains focus on positive examples (rare GO terms)
- Helps with extreme class imbalance (some GO terms appear in <1% of proteins)

**Formula:**
```
ASL = -focal_weight_pos * log(p) - focal_weight_neg * log(1-p_clipped)

where:
  focal_weight_pos = (1 - p)^gamma_pos
  focal_weight_neg = p_clipped^gamma_neg
  p_clipped = max(0, p - clip)
```

### 3. Class-Prior Bias Initialization

**Motivation:** Start with calibrated predictions based on training data distribution.

**Implementation:**
```python
# Compute class frequencies from training set
p = (count of positive examples) / (total samples)

# Initialize output bias
bias = log(p / (1 - p))
```

**Benefits:**
- Model starts with realistic prior probabilities
- Faster initial convergence
- Better calibration (predicted probabilities match true frequencies)
- Improved Fmax calculation (threshold-dependent metric)

**Applied to:** All three output heads (MF, BP, CC) independently

## Training Configuration

### Optimizer Settings (Same as v2)
- **Optimizer:** AdamW
- **Learning Rate:** 1e-3 (0.001)
- **Weight Decay:** 1e-4 (0.0001)
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=5)

### Training Parameters
- **Batch Size:** 4
- **Gradient Accumulation:** 8 steps
- **Effective Batch Size:** 32 graphs
- **Early Stopping Patience:** 15 epochs
- **Gradient Clipping:** 1.0
- **AMP:** Disabled by default

## Experimental Results

### Test Performance (Epoch 35, Early Stopped)

| Ontology | Fmax  | AUPRC | Threshold | vs Baseline |
|----------|-------|-------|-----------|-------------|
| **MF**   | 0.1635| 0.1154| 0.51      | ⬇️ -54.6%   |
| **BP**   | 0.1389| 0.0891| 0.35      | ⬇️ -48.6%   |
| **CC**   | 0.1614| 0.1253| 0.43      | ⬇️ -55.2%   |
| **Combined** | 0.1423 | 0.0965 | 0.35 | ⬇️ -52.6% |

**Baseline (v2) for Comparison:**
- MF: 0.36, BP: 0.27, CC: 0.36, Combined: 0.30

### Training Dynamics

#### Best Performance During Training
- **Best Validation Loss:** 0.0610 (epoch 20)
- **Best Combined Fmax:** 0.1555 (epoch 1)
- **Final Test Loss:** 0.0629

#### Training Stopped Early
- **Epoch:** 35 / 100
- **Reason:** Early stopping patience (15 epochs) exceeded
- **Total Time:** 18.0 minutes

#### Learning Rate Schedule
- Epochs 1-11: LR = 1e-3
- Epochs 12-25: LR = 5e-4 (reduced after plateau)
- Epochs 26-31: LR = 2.5e-4 (reduced again)
- Epochs 32-35: LR = 1.25e-4 (final reduction)

### Prediction Statistics

**Observation:** Model predictions are higher than baseline

| Ontology | Mean Prediction | Max Prediction | Optimal Threshold |
|----------|----------------|----------------|-------------------|
| MF       | 0.0922-0.1261  | ~1.0          | 0.51 (v3) vs 0.11 (v2) |
| BP       | 0.1118-0.1614  | ~1.0          | 0.35 (v3) vs 0.16 (v2) |
| CC       | 0.1257-0.1524  | ~1.0          | 0.43 (v3) vs 0.11 (v2) |

**Analysis:** Higher prediction values → Higher optimal thresholds → Different operating point

## Analysis of Results

### What Happened

1. **Higher Prediction Values**
   - v3 predictions are generally higher (mean ~0.10-0.15 vs v2 ~0.02-0.10)
   - Likely due to bias initialization (starting from class priors)
   - ASL may also contribute by focusing less on hard negatives

2. **Different Threshold Range**
   - Optimal thresholds shifted higher (0.35-0.51 vs 0.11-0.16)
   - Indicates model is operating in different probability regime
   - May need threshold calibration

3. **Early Stopping**
   - Stopped at epoch 35 (v2 ran ~47+ epochs)
   - Validation loss plateaued early (0.0610 at epoch 20)
   - Best Fmax occurred in epoch 1, suggesting overfit or convergence issues

4. **Loss Weighting Impact**
   - BP weighted 0.5× may have reduced its contribution too much
   - MF and CC also underperforming suggests systematic issue

### Potential Issues

1. **ASL Settings May Be Too Conservative**
   - `gamma_pos=0` might not focus enough on positives
   - `gamma_neg=2` might be too aggressive on negatives
   - `clip=0.05` might be too small

2. **Bias Initialization**
   - May have pushed model into different optimization landscape
   - Starting from high probabilities could hinder learning
   - Class frequencies might not translate well to logit space

3. **Loss Weighting**
   - 0.5× weight on BP might be too low
   - Current weights: MF=1.0, CC=0.7, BP=0.5
   - May need rebalancing based on validation performance

4. **Training Dynamics**
   - Model converged quickly but to suboptimal solution
   - Suggests possible issues with:
     - Learning rate (might need different schedule)
     - Loss landscape (ASL + weighting + bias init interaction)
     - Optimization (might need different optimizer settings)

## Output Structure

```
output_v3/
├── checkpoints/
│   ├── best_loss.pt      # Best by validation loss
│   ├── best_fmax.pt      # Best by combined Fmax
│   ├── latest.pt         # Most recent checkpoint
│   ├── history.json      # Full training history
│   └── test_results.json # Final test metrics with settings
└── evaluation_report.txt  # Human-readable summary
```

**Note:** All v3 outputs stored separately to preserve baseline results in `output/`.

## Usage

### Basic Training
```bash
python train_v3.py --graphs-dir output/graphs
```

### With Custom Settings
```bash
python train_v3.py \
    --graphs-dir output/graphs \
    --annotation-file annotations/nrPDB-GO_2019.06.18_annot.tsv \
    --output-dir output_v3 \
    --batch-size 4 \
    --epochs 100 \
    --lr 0.001 \
    --grad-accum 8
```

### Adjust ASL Parameters
```bash
# More aggressive negative down-weighting
python train_v3.py --graphs-dir output/graphs --asl-gamma-neg 4.0

# Add positive focusing
python train_v3.py --graphs-dir output/graphs --asl-gamma-pos 1.0

# Larger clip
python train_v3.py --graphs-dir output/graphs --asl-clip 0.1
```

### Disable Bias Initialization
```bash
# Compare with/without bias init
python train_v3.py --graphs-dir output/graphs --no-bias-init
```

### Enable Mixed Precision
```bash
python train_v3.py --graphs-dir output/graphs --use-amp
```

## Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--graphs-dir` | `output/graphs` | Directory with preprocessed graphs |
| `--annotation-file` | `annotations/...` | GO annotation TSV file |
| `--output-dir` | `output_v3` | Output directory (separate from v2) |
| `--batch-size` | 4 | Batch size |
| `--hidden-channels` | 128 | Hidden layer dimension |
| `--epochs` | 100 | Number of training epochs |
| `--lr` | 0.001 | Learning rate |
| `--grad-accum` | 8 | Gradient accumulation steps |
| `--asl-gamma-pos` | 0.0 | ASL gamma for positives |
| `--asl-gamma-neg` | 2.0 | ASL gamma for negatives |
| `--asl-clip` | 0.05 | ASL probability clip |
| `--no-bias-init` | False | Disable class-prior bias init |
| `--use-amp` | False | Enable mixed precision |
| `--resume` | None | Resume from checkpoint |

## Recommendations for Improvement

### 1. Hyperparameter Tuning

**ASL Settings:**
```bash
# Try more aggressive settings
--asl-gamma-pos 1.0 --asl-gamma-neg 4.0 --asl-clip 0.05

# Or match original ASL paper
--asl-gamma-pos 1.0 --asl-gamma-neg 4.0 --asl-clip 0.05
```

**Loss Weights:**
```bash
# Try less aggressive BP down-weighting
MF = 1.0, CC = 0.8, BP = 0.7

# Or equal weighting with just ASL
MF = 1.0, CC = 1.0, BP = 1.0
```

### 2. Training Duration

```bash
# Disable early stopping or increase patience
# In code: early_stopping_patience = 25 or 30
```

### 3. Learning Rate

```bash
# Try lower initial LR
--lr 0.0005

# Or higher LR with warmup
--lr 0.002  # with manual warmup schedule
```

### 4. Ablation Studies

Test each component individually:

**A. ASL Only:**
- Disable bias init, keep loss weights equal
- Isolate ASL impact

**B. Loss Weights Only:**
- Use standard BCE, disable bias init
- Isolate weighting impact

**C. Bias Init Only:**
- Use standard BCE, equal weights
- Isolate bias init impact

**D. Combinations:**
- ASL + Bias Init (no weights)
- Weights + Bias Init (no ASL)
- Compare to baseline and full v3

### 5. Threshold Calibration

Since v3 operates at different probability range:
```python
# Post-training threshold search
# Search [0.01, 0.95] with finer granularity
# Separately for each ontology
```

## Expected Use Cases

Despite current results, v3 techniques have proven value in literature:

1. **Extreme Imbalance** - When class distribution is very skewed
2. **Rare Class Recall** - When missing rare labels is costly
3. **Calibration** - When predicted probabilities must match true frequencies
4. **Multi-Task** - When balancing multiple objectives with different scales

## Comparison: v2 vs v3

| Aspect | v2 (Baseline) | v3 (Enhanced) |
|--------|---------------|---------------|
| **Loss Function** | BCE (equal weights) | ASL + ontology weights |
| **Initialization** | Random bias | Class-prior bias |
| **Fmax (Combined)** | 0.30 ✅ | 0.14 ⚠️ |
| **Training Time** | ~47 epochs | 35 epochs (early stop) |
| **Thresholds** | 0.11-0.16 | 0.35-0.51 |
| **Prediction Mean** | 0.02-0.10 | 0.09-0.15 |
| **Maturity** | Stable ✅ | Experimental ⚠️ |

## Next Steps

1. **Debug Current Implementation**
   - Verify ASL implementation against original paper
   - Check bias initialization correctness
   - Validate loss weighting computation

2. **Hyperparameter Search**
   - Grid search ASL parameters
   - Test different loss weight combinations
   - Experiment with learning rates

3. **Ablation Studies**
   - Test each enhancement separately
   - Identify which component(s) cause issues
   - Find optimal combination

4. **Extended Training**
   - Train for full 100 epochs
   - Increase early stopping patience
   - Monitor validation metrics more carefully

5. **Alternative Approaches**
   - Try Focal Loss instead of ASL
   - Test class-balanced sampling
   - Experiment with curriculum learning

## When to Use v3

**Current Recommendation:** Use v2 (baseline) for production.

**Future Use (after tuning):**
- When v2 struggles with rare GO terms
- After ablation studies identify working configuration
- For applications requiring calibrated probabilities
- When class imbalance is extreme (>1000:1 ratios)

## Related Files

- **Implementation:** [train_v3.py](train_v3.py) - Complete training script
- **Baseline:** [train_v2.py](train_v2.py) - Comparison baseline
- **Model:** [model_stable.py](model_stable.py) - Shared architecture
- **Documentation:** [TRAIN_V2_DOCUMENTATION.md](TRAIN_V2_DOCUMENTATION.md) - Baseline docs

## References

1. **Asymmetric Loss:**
   - Ridnik et al. "Asymmetric Loss For Multi-Label Classification" ICCV 2021
   - Paper: https://arxiv.org/abs/2009.14119

2. **Class Imbalance:**
   - Lin et al. "Focal Loss for Dense Object Detection" ICCV 2017
   - Class-prior initialization: Standard practice in imbalanced learning

3. **Protein Function Prediction:**
   - CAFA (Critical Assessment of protein Function Annotation) challenges
   - Fmax metric standard in protein function prediction

## Changelog

### Version 3.0 (Current - Experimental)
- ➕ Asymmetric Loss (ASL) with conservative settings
- ➕ Ontology-aware loss weighting (MF=1.0, CC=0.7, BP=0.5)
- ➕ Class-prior bias initialization
- ➕ Separate output directories (output_v3/)
- ➕ Enhanced logging with per-ontology loss tracking
- ⚠️ Lower performance than baseline (requires tuning)

## Known Issues

1. **Lower Fmax than Baseline** - Requires hyperparameter tuning
2. **Early Stopping** - Converges quickly but suboptimally
3. **High Optimal Thresholds** - Different probability calibration
4. **Component Interaction** - ASL + Weights + Bias Init may conflict

## Contributing

To improve v3:
1. Run ablation studies (see recommendations)
2. Document results in this file
3. Update hyperparameters based on findings
4. Share successful configurations

## License

Same as main project.
