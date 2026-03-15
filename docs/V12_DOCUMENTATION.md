# v12 Architecture Documentation

## Executive Summary

**Status**: ✅ Complete and validated on your run  
**Run Command**: `python run_pipeline_v12.py --output-dir output_v12 --graphs-dir output_v10/graphs_v10`  
**Best Validation Performance**: **0.6790** Fmax (best of raw/prop) @ epoch 85  
**Test Performance (raw)**: **0.6562** combined Fmax (per-class)  
**Test Performance (propagated)**: **0.6500** combined Fmax (per-class)  
**Delta vs v11 (raw)**: **+0.0024** (0.6538 → 0.6562)  
**Training Time**: ~41.9h on RTX 4060 8GB  

v12 adds **GO-DAG-aware learning** on top of v11:

1. **Hierarchical consistency loss** during training (penalizes $P(child) > P(parent)$)
2. **Ancestor propagation** during evaluation/testing (true-path max propagation)
3. **Ancestor-closure verification** for dataset sanity checking

---

## Key Architectural Differences: v11 vs v12

| Component | **v11** | **v12** |
| --- | --- | --- |
| Base model | ProteinGNNv11 | ProteinGNNv11 (unchanged) |
| Graphs | v10 merged multi-chain graphs | Same |
| ESM2 | Gated per-residue fusion | Same |
| Label heads | LabelEmbeddingHead (MF/BP/CC) | Same |
| Co-occurrence regularizer | Enabled | Enabled |
| **GO hierarchy loss** | ❌ | ✅ `HierarchicalConsistencyLoss` |
| **Ancestor propagation** | ❌ | ✅ `AncestorPropagator` |
| **Closure verification** | ❌ | ✅ at pipeline startup |
| Metric reporting | Raw Fmax | Raw + Propagated Fmax |

---

## v12 Additions in Detail

### 1) HierarchicalConsistencyLoss

For each ontology edge $(child \rightarrow parent)$, v12 penalizes violations:

$$
\text{violation} = \max(0, \sigma(z_{child}) - \sigma(z_{parent}) + m)
$$

where $m$ is margin (`--hier-margin`, default `0.0`).

Total hierarchy loss is weighted by `--hier-weight` (default `0.05`) and added to standard training loss.

### 2) AncestorPropagator

At eval/test, predictions are propagated upward in GO DAG using max pooling over descendants:

$$
P_{prop}(ancestor) = \max\big(P_{raw}(ancestor), \max_{d \in descendants(ancestor)} P_{raw}(d)\big)
$$

This enforces true-path consistency in predictions.

### 3) Ancestor Closure Verification

Before training, v12 checks whether ground-truth annotations already include ancestor terms.

This matters because:
- If annotations are already closed, hierarchy modules mostly regularize consistency.
- If not closed, hierarchy modules can correct hidden supervision inconsistencies.

---

## GO-DAG Statistics from Your Run

From `annotations/go-basic.obo`:
- Parsed terms: **38,736**
- Parsed direct edges: **65,124**

Vocabulary-restricted DAG used in training:
- MF: 489 terms → 463 DAG edges
- BP: 1943 terms → 2663 DAG edges
- CC: 320 terms → 378 DAG edges

Ancestor matrix density (vocab-restricted):
- MF: 489×489 with 1057 ancestor links
- BP: 1943×1943 with 9764 ancestor links
- CC: 320×320 with 1020 ancestor links

---

## Ancestor Closure Results (Ground Truth)

### Sampled check in v12 pipeline log
- MF closure: 0.974
- BP closure: 0.980
- CC closure: 0.966

### Full-dataset check (post-run audit)
- MF closure: **0.972**
- BP closure: **0.974**
- CC closure: **0.961**

Protein-level strict violations (at least one missing vocab ancestor):
- MF: **2391 / 36641** (6.53%)
- BP: **4988 / 36641** (13.61%)
- CC: **1326 / 36641** (3.62%)

**Interpretation**: annotations are mostly, but not fully, ancestor-closed.

---

## Training Configuration (Your Run)

| Parameter | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| Parameters | 1,831,493 |
| Batch size | 16 |
| Gradient accumulation | 1 |
| Effective batch | 16 |
| Learning rate | 5e-4 (OneCycleLR) |
| Epochs | 100 |
| Early stopping patience | 20 |
| AMP | Enabled |
| Gradient checkpointing | Enabled |
| Hierarchy loss | Enabled (`weight=0.05`, `margin=0.0`) |
| Propagation | Enabled |
| ESM2 coverage | 100% test coverage |

---

## Final Test Results (v12)

### Global-threshold Fmax
- MF: 0.7713 (AUPRC 0.7836)
- BP: 0.5594 (AUPRC 0.5324)
- CC: 0.5044 (AUPRC 0.4583)
- Combined: 0.6117

### Per-class-threshold Fmax (raw)
- MF: **0.7637**
- BP: **0.6507**
- CC: **0.5543**
- Combined: **0.6562**

### Per-class-threshold Fmax (propagated)
- MF: 0.7585
- BP: 0.6454
- CC: 0.5460
- Combined: 0.6500
- Propagation gain: **-0.0063**

---

## Comparison with Previous Versions

| Version | MF | BP | CC | Combined |
| --- | ---: | ---: | ---: | ---: |
| v7 | 0.5241 | 0.4703 | 0.5317 | 0.5087 |
| v10 | 0.6221 | 0.5144 | 0.4367 | 0.5244 |
| v11 | 0.7647 | 0.6508 | 0.5458 | 0.6538 |
| **v12 raw** | **0.7637** | **0.6507** | **0.5543** | **0.6562** |
| v12 prop | 0.7585 | 0.6454 | 0.5460 | 0.6500 |

### v11 → v12 (raw) takeaway
- MF: -0.0010 (flat)
- BP: -0.0001 (flat)
- CC: +0.0085 (improved)
- Combined: +0.0024 (small overall gain)

---

## Why Propagation Underperformed in This Run

Even though DAG propagation is theoretically helpful, your run shows a negative propagation gain.

Likely reasons:
1. **Predictions are already mostly hierarchy-consistent** due to hierarchy loss.
2. **Ground truth is mostly ancestor-closed**, so forced upward max-propagation can over-smooth probabilities.
3. Per-class threshold tuning on raw outputs may already optimize precision/recall tradeoff better for this split.

---

## Recommended Next Iterations

### 1) Evaluate current checkpoint without propagation
```bash
python run_pipeline_v12.py --test-only --no-propagation --output-dir output_v12 --graphs-dir output_v10/graphs_v10
```

### 2) Train with lighter hierarchy regularization
```bash
python run_pipeline_v12.py --output-dir output_v12_hw001 --graphs-dir output_v10/graphs_v10 --hier-weight 0.01 --no-propagation
```

### 3) Propagation-only ablation (no hierarchy loss)
```bash
python run_pipeline_v12.py --output-dir output_v12_prop_only --graphs-dir output_v10/graphs_v10 --no-hier-loss
```

### 4) v11-equivalent control using v12 code path
```bash
python run_pipeline_v12.py --output-dir output_v12_control --graphs-dir output_v10/graphs_v10 --no-hier-loss --no-propagation
```

---

## Output Artifacts

- Pipeline log: `output_v12/pipeline_log.json`
- Test results: `output_v12/checkpoints/test_results.json`
- Comparison report: `output_v12/v12_comparison.json`
- Full console log: `output_v12/logs/v12.txt`

---

## Reproducibility Notes

- Data split remains consistent with v11 (`seed=42`, train/val/test = 0.8/0.1/0.1).
- v12 reuses v10 graph files and v11 ESM2 embeddings.
- For fair ablations, keep all settings fixed except the target flag (`--no-propagation`, `--no-hier-loss`, `--hier-weight`).

---

## Conclusion

v12 successfully integrates GO-DAG-aware training and validates closure quality. On your run, the **best practical setting is raw v12 output** (without propagation at test-time), giving a small combined gain over v11, primarily from CC improvements while MF/BP remain roughly unchanged.
