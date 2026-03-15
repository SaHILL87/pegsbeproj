# V5 Experiment Report: Pretrained Residue Embeddings

## Executive Summary

**v5** replaces the 20-dimensional one-hot amino acid node features in v2 with **1280-dimensional ESM-2 pretrained residue embeddings**, projected to 128 dimensions via a single linear layer.

This is the **final model upgrade attempt**. The decision criteria is strict:
- If MF Fmax or Combined Fmax improves by **≥ 0.03** → **Adopt v5**
- Otherwise → **Freeze v2 permanently**

---

## Experiment Design

### Hypothesis
The bottleneck in v2 performance is not the GNN architecture but the **representation quality** of amino acid features. Pretrained language model embeddings capture evolutionary and structural information that one-hot encoding cannot.

### Changes from v2 (Minimal)
| Component | v2 | v5 | Change |
|-----------|----|----|--------|
| Node features | 20-dim one-hot | 1280-dim ESM-2 → 128-dim projection | ✓ Changed |
| Graph topology | KD-tree, threshold=8Å | Same | ✗ Unchanged |
| Edge features | Distance-based RBF | Same | ✗ Unchanged |
| GNN architecture | 3× GINEConv | Same | ✗ Unchanged |
| Hidden dim | 128 | Same | ✗ Unchanged |
| Pooling | Global mean | Same | ✗ Unchanged |
| Loss | BCEWithLogitsLoss | Same | ✗ Unchanged |
| Optimizer | AdamW (lr=0.001) | Same | ✗ Unchanged |
| Batch size | 4 (effective 32) | Same | ✗ Unchanged |
| Epochs | 100 | Same | ✗ Unchanged |

### Absolute Constraints Satisfied
- ❌ No graph connectivity changes
- ❌ No distance threshold changes
- ❌ No GNN architecture changes
- ❌ No attention/transformers in GNN
- ❌ No ASL/focal loss
- ❌ No hyperparameter tuning
- ❌ No mixing one-hot + embeddings
- ✅ Only node features changed

---

## Implementation Details

### Embedding Model
- **Model**: ESM-2 (esm2_t33_650M_UR50D)
- **Parameters**: 650M
- **Output dimension**: 1280 per residue
- **Extraction mode**: Frozen (no gradient flow)
- **Caching**: Pre-extracted and saved as .pt files

### Projection Layer
```python
# SINGLE linear layer (per v5 spec - no MLP stacks)
self.input_proj = nn.Linear(1280, 128)
```

### Memory Impact
| Component | v2 Parameters | v5 Parameters | Difference |
|-----------|---------------|---------------|------------|
| Input projection | 2,688 | 163,968 | +161,280 |
| GINEConv layers | ~200K | Same | 0 |
| Prediction heads | ~400K | Same | 0 |
| **Total** | ~600K | ~760K | **+160K** |

Extra memory: **~640 KB** (negligible for 8GB GPU)

---

## Files Created

| File | Purpose |
|------|---------|
| `extract_embeddings_v5.py` | ESM-2 embedding extraction with caching |
| `pdb_to_pyg_v5.py` | Graph regeneration with embeddings |
| `model_v5.py` | v5 model with projection layer |
| `train_v5.py` | Training script (identical protocol to v2) |

---

## Execution Steps

### Step 1: Extract ESM-2 Embeddings
```bash
# Install ESM
pip install fair-esm

# Extract embeddings for all PDB files
python extract_embeddings_v5.py \
    --pdb_dir output/pdbs_subset \
    --output_dir output_v5/embeddings \
    --device cuda
```

**Expected time**: 30-60 min for ~30K chains (one-time cost)

### Step 2: Generate v5 Graphs
```bash
python pdb_to_pyg_v5.py \
    --pdb_dir output/pdbs_subset \
    --embedding_dir output_v5/embeddings \
    --output_dir output_v5/graphs_v5
```

**Expected time**: 5-10 min

### Step 3: Train v5 Model
```bash
python train_v5.py \
    --graphs-dir output_v5/graphs_v5 \
    --checkpoint-dir output_v5/checkpoints \
    --epochs 100
```

**Expected time**: Similar to v2 training

### Step 4: Compare Results
```bash
python train_v5.py --compare
```

---

## Results

### v2 Benchmark (from test_results.json)
| Metric | Value |
|--------|-------|
| MF Fmax | 0.3146 |
| BP Fmax | 0.2174 |
| CC Fmax | 0.2859 |
| Combined Fmax | 0.2431 |
| Combined AUPRC | 0.1917 |

### v5 Results
| Metric | Value | Δ from v2 |
|--------|-------|-----------|
| MF Fmax | _TBD_ | _TBD_ |
| BP Fmax | _TBD_ | _TBD_ |
| CC Fmax | _TBD_ | _TBD_ |
| Combined Fmax | _TBD_ | _TBD_ |
| Combined AUPRC | _TBD_ | _TBD_ |

---

## Decision Criteria

### Adoption Threshold: Δ ≥ 0.03

**If MF Fmax improvement ≥ 0.03 OR Combined Fmax improvement ≥ 0.03:**
```
✅ v5 becomes the new benchmark
```

**Otherwise:**
```
❌ Representation is no longer the bottleneck
→ Freeze v2 permanently
→ Stop model iteration
```

---

## Final Decision

**Status**: _PENDING (run training to complete)_

**Decision**: _TBD_

**Recommendation**: _TBD_

---

## Appendix: Prior Experiments

| Version | Change | Result |
|---------|--------|--------|
| v2 | Baseline (one-hot + GINEConv) | MF Fmax ≈ 0.31 |
| v3 | ASL + bias init | ❌ Regressed |
| v4 | Physicochemical features | ❌ Regressed |
| GraphSAGE | Architecture change | ❌ Regressed |
| v5 | ESM-2 embeddings | _TBD_ |

**Conclusion**: Architecture and handcrafted features are not the bottleneck. Pretrained embeddings are the final high-ROI direction to explore.

---

## References

1. ESM-2: Lin et al. "Evolutionary-scale prediction of atomic-level protein structure with a language model" (2023)
2. GINEConv: Hu et al. "Strategies for Pre-training Graph Neural Networks" (2020)
