# V4 Experiment Report: Physicochemical Node Features

**Date:** January 25, 2026  
**Status:** ❌ REJECTED  
**Verdict:** Revert to V2 baseline

---

## Executive Summary

V4 attempted to improve protein function prediction by enriching node features with 8 physicochemical amino acid properties. **The experiment failed** - performance degraded significantly across all ontologies (-20% to -33% relative decline).

---

## Experiment Design

### Hypothesis
Adding physicochemical properties (hydrophobicity, charge, polarity, etc.) to amino acid representations would provide the GNN with richer biochemical information, improving function prediction.

### Changes from V2 Baseline
| Component | V2 (Baseline) | V4 (Experiment) |
|-----------|---------------|-----------------|
| Node features | 20-dim (one-hot AA) | 28-dim (one-hot + physico) |
| Model params | 321,599 | 322,623 (+1,024) |
| Architecture | GINEConv | GINEConv (identical) |
| Loss function | BCE | BCE (identical) |
| Hyperparameters | - | All identical |

### Physicochemical Properties Added (8 features)
1. **Hydrophobicity** - Kyte-Doolittle scale, normalized [0,1]
2. **Charge** - At pH 7.4 (-1, 0, +1) → normalized
3. **Polarity** - Binary (polar/non-polar)
4. **Molecular Weight** - Normalized by max (204.23 Da)
5. **Aromaticity** - Binary (F, W, Y, H)
6. **Side-chain Volume** - Normalized Å³
7. **pKa Side Chain** - Normalized, 0.5 for non-ionizable
8. **H-bond Donors** - Count normalized [0,1]

---

## Results

### Performance Comparison

| Metric | V2 Baseline | V4 Result | Absolute Δ | Relative Δ |
|--------|-------------|-----------|------------|------------|
| **MF Fmax** | 0.360 | 0.286 | -0.074 | **-20.6%** |
| **BP Fmax** | 0.270 | 0.197 | -0.074 | **-27.2%** |
| **CC Fmax** | 0.360 | 0.243 | -0.117 | **-32.6%** |
| **Combined** | 0.300 | 0.212 | -0.089 | **-29.5%** |

### Training Dynamics
- **Epochs trained:** 44/100 (early stopping)
- **Best val loss:** 0.0550
- **Training time:** 16.4 minutes
- **Peak validation Fmax:** ~0.33 Combined (epoch 29)

### Learning Curve Observations
```
Epoch  MF     BP     CC     Combined
------------------------------------
1      0.06   0.12   0.17   0.12
10     0.22   0.24   0.33   0.26
20     0.28   0.25   0.32   0.28
29     0.31   0.26   0.35   0.30  ← Best
44     0.29   0.20   0.24   0.21  ← Final (degraded)
```

---

## Analysis

### Why Did V4 Fail?

#### 1. **Feature Redundancy / Noise Introduction**
The physicochemical properties may be redundant with what the GNN already learns from:
- Graph structure (spatial relationships encode hydrophobic cores, charged surfaces)
- Edge features (distances already capture packing effects)
- The one-hot encoding implicitly contains AA identity → model can learn mappings

#### 2. **Feature Scale Mismatch**
Despite normalization to [0,1]:
- One-hot features are sparse binary (exactly one 1, nineteen 0s)
- Physicochemical features are dense continuous
- The input projection may struggle to balance these modalities

#### 3. **Increased Input Dimensionality Without Benefit**
- 28-dim vs 20-dim input requires more parameters in first projection
- More parameters → more data needed → possible overfitting on small dataset
- 1,604 training proteins may be insufficient for richer representations

#### 4. **Information Leakage Concern (Ruled Out)**
- Features are derived from amino acid type only
- No target label information was used
- This is NOT the cause of failure

#### 5. **Optimization Landscape Change**
- Adding features changed the loss landscape
- Learning rate may need re-tuning for new input distribution
- However, we intentionally kept hyperparameters fixed for fair comparison

### Comparison with Previous Experiments

| Experiment | Change | MF Fmax | Combined | Status |
|------------|--------|---------|----------|--------|
| V2 Baseline | - | 0.360 | 0.300 | ✅ KEEP |
| GraphSAGE A | Architecture | 0.304 | 0.252 | ❌ -15% |
| GraphSAGE B | Architecture | 0.242 | 0.201 | ❌ -33% |
| **V4 Physico** | **Features** | **0.286** | **0.212** | **❌ -29%** |

**Pattern:** Both architecture changes AND feature enrichment degraded performance. The V2 baseline appears well-tuned for this dataset size.

---

## Conclusions

### Key Takeaways

1. **Simple representations work better** for small datasets (~1,600 proteins)
2. **One-hot encoding is sufficient** - the GNN learns necessary mappings
3. **Feature engineering ≠ automatic improvement** - can introduce noise
4. **V2 baseline is robust** - two different modification approaches failed

### Recommendations

1. **Revert to V2 baseline** (`model_stable.py`) for production
2. **Do NOT pursue further feature enrichment** without:
   - Significantly more training data (10,000+ proteins)
   - Careful feature selection / ablation studies
   - Hyperparameter re-optimization

3. **Alternative directions to explore:**
   - Pre-training on larger unlabeled protein datasets
   - Sequence-based features (ESM embeddings)
   - Multi-task learning across ontologies
   - Ensemble methods with V2 as base

---

## Files Created (for reference)

```
output_v4/
├── checkpoints/
│   ├── best.pt          # V4 model weights (DO NOT USE)
│   ├── latest.pt
│   └── history.json
├── logs/
│   ├── train_v4.txt
│   └── evaluate_v4.txt
├── v4_comparison_report.json
└── V4_EXPERIMENT_REPORT.md  # This document

Scripts created:
├── residue_features.py    # Physicochemical encoder
├── pdb_to_pyg_v4.py      # V4 graph generation
├── model_v4.py           # V4 model (28-dim input)
├── dataset_v4.py         # V4 dataset loader
├── train_v4.py           # V4 training script
├── convert_v2_to_v4.py   # V2→V4 graph converter
└── run_pipeline_v4.py    # V4 pipeline orchestration
```

---

## Decision

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   DECISION: REJECT V4                                       │
│                                                             │
│   • MF Fmax dropped from 0.36 → 0.29 (-20%)                │
│   • Combined Fmax dropped from 0.30 → 0.21 (-29%)          │
│   • No ontology showed improvement                          │
│                                                             │
│   ACTION: Continue using V2 baseline (model_stable.py)      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

*Report generated: January 25, 2026*
