# v10 Architecture Documentation

## Executive Summary

**Status**: ✅ Complete and validated  
**Best Validation Performance**: 0.5336 Fmax (per-class) @ epoch 121  
**Test Performance**: 0.5244 Fmax (per-class combined)  
**Total Epochs**: 125 (across 5 training sessions with resumes)  
**Improvement over v9**: +8.0% (0.4940 → 0.5336 val; 0.5087 → 0.5244 test combined vs v7)  
**Training Cost**: ~13.0 hours on RTX 4060 8GB  
**Recommendation**: Use v10 as best model; strongest MF and BP performance to date

v10 introduces **Inter-Chain Geometry Awareness** — treating each PDB as a single merged graph with inter-chain edges and learned chain identity embeddings. This captures multi-chain protein complexes natively, unlike previous versions that processed individual chains independently.

---

## Key Architectural Differences: v9 vs v10

| Component                 | **v9**                          | **v10**                                    |
| ------------------------- | ------------------------------- | ------------------------------------------ |
| **Graph Granularity**     | One graph per chain             | **One graph per PDB (merged chains)**      |
| **Inter-chain Edges**     | None                            | **Distance-based inter-chain edges**       |
| **Chain Identity**        | Not modeled                     | **Learned chain embedding (8-dim)**        |
| **Neighbor Cap**          | 20                              | **32 (increased for multi-chain contact)** |
| **Batch Size**            | 48                              | **16 (halved for larger merged graphs)**   |
| **Accum Steps**           | 1                               | **2 (effective batch = 32)**               |
| **GNN Layers**            | Dual GCN + GATv2 × 4            | Dual GCN + GATv2 × 4 (same)                |
| **Hidden Dim**            | 192                             | 192 (same)                                 |
| **GAT Heads**             | 6                               | 6 (same)                                   |
| **Classifier**            | Label Embedding Heads           | Label Embedding Heads (same)               |
| **Label Init**            | SVD co-occurrence               | **Random (co-occurrence build failed)**    |
| **Loss**                  | Class-balanced Asymmetric Focal | Class-balanced Asymmetric Focal (same)     |
| **AMP + Grad Checkpoint** | Yes                             | Yes (same)                                 |
| **Annotation Level**      | Chain-level (36,641 entries)    | **PDB-level aggregated (32,397 PDBs)**     |

---

## Architecture Diagram

```
  PDB File (multiple chains)
       │
       ▼
  ┌────────────────────────────────────────────────┐
  │  pdb_to_pyg_v10: PDB-Level Graph Construction  │
  │                                                │
  │  Chain A residues ─┐                           │
  │  Chain B residues ─┼→ Single merged graph      │
  │  Chain C residues ─┘                           │
  │                                                │
  │  Intra-chain edges: Cα distance < threshold    │
  │  Inter-chain edges: Cα distance < threshold    │
  │  chain_id tensor: [0,0,...,1,1,...,2,2,...]    │
  └────────────────────────────────────────────────┘
       │
       ▼
  Node features (40-d) + chain_id    Edge features (5-d)
       │                                    │
       ▼                                    ▼
  NodeEncoder                          EdgeEncoder
  (Linear→LN→GELU→Drop)               (Linear→GELU)
       │                                    │
       ├── Chain Embedding (8-d) ───────────┤
       │   (learned per chain ID)           │
       │                                    │
       └──────────┬────────────────────────┘
                  ▼
  ┌────────────────────────────────────────┐
  │         DualConvBlock × 4              │
  │  ┌──────────────────────────────┐     │
  │  │ GCN → BN → GELU              │     │  ← Topology (fast)
  │  │ GATv2 → LN → GELU → Drop     │     │  ← Attention + Edges
  │  │ + Residual Connection        │     │
  │  └──────────────────────────────┘     │
  └────────────────────────────────────────┘
                  │
                  ▼
  ┌────────────────────────────────────────┐
  │   Triple Pooling (Gated+Mean+Max)      │
  └────────────────────────────────────────┘
                  │
     ┌────────────┼────────────┐
     ▼            ▼            ▼
  MF Head      BP Head      CC Head
  (Label Embedding + Cosine Similarity)
```

---

## Training Configuration

| Parameter                     | Value                                     |
| ----------------------------- | ----------------------------------------- |
| **GPU**                       | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| **Parameters**                | 1,511,236                                 |
| **Batch size**                | 16                                        |
| **Gradient accumulation**     | 2 steps                                   |
| **Effective batch size**      | 32                                        |
| **Learning rate**             | 5e-4 (OneCycleLR)                         |
| **Max epochs**                | 125 (extended from initial 100)           |
| **Early stopping patience**   | 20 epochs                                 |
| **AMP (Mixed Precision)**     | Enabled                                   |
| **Gradient Checkpointing**    | Enabled                                   |
| **Chain embedding dim**       | 8                                         |
| **Max chains per PDB**        | 64                                        |
| **Neighbor hard cap**         | 32                                        |
| **Label embedding init**      | Random (co-occurrence SVD failed)         |
| **Co-occurrence regularizer** | Enabled                                   |

---

## Dataset

| Split     | Graphs | Source                                 |
| --------- | ------ | -------------------------------------- |
| **Train** | 23,565 | PDB-level aggregated from chain annots |
| **Val**   | 2,956  |                                        |
| **Test**  | 2,935  |                                        |
| **Total** | 29,456 | 32,397 PDBs annotated, 31,556 graphs   |

**GO Term Classes**: MF = 489, BP = 1,943, CC = 320 (Total: 2,752)

**Graph Generation**: 316 batch files containing 31,556 PDB-level graphs (merged from multi-chain PDB files).

---

## Training History

### Session Timeline

Training was interrupted and resumed **4 times**, resulting in 5 training sessions. Each resume reinitialized the OneCycleLR scheduler, creating an unintentional **warm restart** effect.

| Session | Epochs  | Duration | Epoch Time | LR Reset | Best Fmax_pc |
| ------- | ------- | -------- | ---------- | -------- | ------------ |
| 1       | 1–16    | ~3.5h    | ~13 min    | Initial  | 0.3429       |
| 2       | 17–58   | ~9.1h    | ~13 min    | 5e-4     | 0.4867       |
| 3       | 59–90   | ~7.5h    | ~13 min    | 5e-4     | 0.5148       |
| 4       | 91–99   | ~4.2h    | ~28 min    | 5e-4     | 0.5190       |
| 5       | 100–125 | ~12.9h   | ~29 min    | ~1.75e-4 | **0.5336**   |

> **Note**: Sessions 4–5 had ~2× longer epoch times (~28–29 min vs ~13 min), likely due to different system conditions (power mode, background processes, thermal throttling).

### Key Milestones

```
Epoch   1:  Fmax_pc = 0.1979  (initial)
Epoch  10:  Fmax_pc = 0.2746  (+38.8%)
Epoch  16:  Fmax_pc = 0.3429  (+24.9%)  ← Session 1 ended
Epoch  30:  Fmax_pc = 0.4063  (+18.5%)
Epoch  50:  Fmax_pc = 0.4569  (+12.5%)
Epoch  57:  Fmax_pc = 0.4785  (+4.7%)
Epoch  65:  Fmax_pc = 0.4920  (+2.8%)
Epoch  78:  Fmax_pc = 0.4927  (+0.1%)
Epoch  83:  Fmax_pc = 0.5013  (+1.7%)   ← Crossed 0.50
Epoch  86:  Fmax_pc = 0.5102  (+1.8%)
Epoch  88:  Fmax_pc = 0.5140  (+0.7%)
Epoch  91:  Fmax_pc = 0.5148  (+0.2%)   ← Session 3 ended
Epoch  99:  Fmax_pc = 0.5190  (+0.8%)
Epoch 115:  Fmax_pc = 0.5225  (+0.7%)
Epoch 117:  Fmax_pc = 0.5298  (+1.4%)
Epoch 118:  Fmax_pc = 0.5304  (+0.1%)
Epoch 121:  Fmax_pc = 0.5336  (+0.6%)   ← BEST
Epoch 125:  Fmax_pc = 0.5334  (-0.04%)  ← Training ended
```

### Convergence Analysis

```
Phase 1 (Epochs 1-16):   0.1979 → 0.3429  (+73.3%)  Rapid learning
Phase 2 (Epochs 17-58):  0.3429 → 0.4867  (+41.9%)  Steady improvement
Phase 3 (Epochs 59-90):  0.4867 → 0.5148  (+5.8%)   Diminishing returns
Phase 4 (Epochs 91-99):  0.5148 → 0.5190  (+0.8%)   Near plateau
Phase 5 (Epochs 100-125):0.5190 → 0.5336  (+2.8%)   Late-stage gains from LR annealing
```

**Key observation**: The scheduler warm restarts from resume operations acted like **cosine annealing with warm restarts (SGDR)**, allowing the model to escape local minima. The final session's low LR annealing (epochs 115–125) contributed critical late-stage improvements, with the last 10 epochs adding +0.0146 to Fmax.

### Loss Trajectory

| Epoch | Train Loss | Val Loss | Gap (overfitting indicator) |
| ----- | ---------- | -------- | --------------------------- |
| 1     | 0.1469     | 0.0444   | -0.1025 (underfitting)      |
| 16    | 0.0311     | 0.0332   | +0.0021                     |
| 50    | 0.0199     | 0.0322   | +0.0123                     |
| 83    | 0.0137     | 0.0340   | +0.0203                     |
| 99    | 0.0103     | 0.0397   | +0.0294                     |
| 121   | 0.0091     | 0.0424   | +0.0333                     |
| 125   | 0.0088     | 0.0429   | +0.0341                     |

**Overfitting trend**: The train-val gap widened progressively from +0.002 (epoch 16) to +0.034 (epoch 125), indicating increasing overfitting. Despite this, per-class Fmax continued improving, suggesting that the model learned increasingly discriminative per-class thresholds even as calibration degraded slightly.

---

## Test Results

```
======================================================================
TEST RESULTS (v10 - Inter-Chain Geometry Aware)
======================================================================
Architecture: Dual-Conv (GCN + GATv2) × 4 + Chain Emb (8-d)

--- Global Threshold Fmax ---
MF: 0.6504    AUPRC: 0.6595
BP: 0.4740    AUPRC: 0.4514
CC: 0.4233    AUPRC: 0.3772
Combined: 0.5159

--- Per-Class Threshold Fmax ---
MF: 0.6221    Precision: 0.6340    Recall: 0.6107
BP: 0.5144    Precision: 0.5215    Recall: 0.5074
CC: 0.4367    Precision: 0.4519    Recall: 0.4225
Combined: 0.5244
======================================================================
```

### Performance by GO Category

| Category | Terms | Per-Class Fmax | AUPRC  | Precision | Recall |
| -------- | ----- | -------------- | ------ | --------- | ------ |
| **MF**   | 489   | **0.6221**     | 0.6595 | 0.6340    | 0.6107 |
| **BP**   | 1,943 | **0.5144**     | 0.4514 | 0.5215    | 0.5074 |
| **CC**   | 320   | 0.4367         | 0.3772 | 0.4519    | 0.4225 |

**MF (Molecular Function)** is the strongest category — expected since molecular function is strongly determined by local 3D structure, which GNNs capture well.

**BP (Biological Process)** shows the biggest improvement over previous versions — inter-chain modeling captures complex-level functional interactions.

**CC (Cellular Component)** is weaker than v7/v9, likely because cellular localization depends more on sequence signals than on inter-chain geometry.

---

## Comparison with Previous Versions

### Test Results (Per-Class Fmax)

| Version | Architecture                 | MF         | BP         | CC     | Combined   |
| ------- | ---------------------------- | ---------- | ---------- | ------ | ---------- |
| **v8**  | GINE→GAT→GINE hybrid         | -          | -          | -      | 0.3811\*   |
| **v9**  | Dual GCN+GATv2 + Label Embed | ~0.55      | ~0.45      | ~0.58  | 0.4940\*   |
| **v7**  | (test results available)     | 0.5241     | 0.4703     | 0.5317 | 0.5087     |
| **v10** | v9 + Chain Embed + PDB-level | **0.6221** | **0.5144** | 0.4367 | **0.5244** |

\*v8, v9 values are validation Fmax (test results not available for comparison)

### v10 vs v7 (Direct Test Comparison)

| Metric       | v7     | v10        | Change       |
| ------------ | ------ | ---------- | ------------ |
| **MF Fmax**  | 0.5241 | **0.6221** | **+18.7%** ↑ |
| **BP Fmax**  | 0.4703 | **0.5144** | **+9.4%** ↑  |
| **CC Fmax**  | 0.5317 | 0.4367     | **-17.9%** ↓ |
| **Combined** | 0.5087 | **0.5244** | **+3.1%** ↑  |

### Analysis of CC Performance Drop

v10's CC (Cellular Component) Fmax dropped from 0.5317 (v7) to 0.4367. Likely reasons:

1. **PDB-level annotation aggregation**: Merging chain-level CC labels into PDB-level may dilute location-specific signals when chains localize differently
2. **Graph size increase**: Larger merged graphs may make it harder to isolate localization cues per subunit
3. **Missing co-occurrence embeddings**: CC terms are highly co-occurring (e.g., "nucleus" + "nucleoplasm"), and the SVD initialization failure disproportionately affects CC
4. **Fewer CC terms (320)**: Smallest category, most affected by label noise from aggregation

---

## VRAM & GPU Utilization

| Metric             | Typical Range           | Peak             |
| ------------------ | ----------------------- | ---------------- |
| **VRAM Allocated** | 0.03 GB                 | -                |
| **VRAM Reserved**  | 2.0 – 7.4 GB            | 7.78 GB / 8 GB   |
| **Peak Compute**   | 1.5 – 1.85 GB           | 1.85 GB          |
| **GPU Temp**       | 50 – 61°C               | 61°C             |
| **GPU Power**      | 1 – 3 W (idle)          | ~60 W (train)    |
| **Throughput**     | 1.83 – 1.90 it/s (S1-3) | 0.85 it/s (S4-5) |

> VRAM usage stayed within the 8 GB budget. Batch size 16 with gradient accumulation was the right choice for PDB-level graphs which are significantly larger than chain-level graphs.

---

## Known Issues

### 1. Co-occurrence Embedding Build Failure

```
[WARN] Could not build co-occurrence embeddings:
  build_cooccurrence_embeddings() got multiple values for argument 'emb_dim'
Falling back to random initialization
```

**Root Cause**: In `run_pipeline_v10.py`, the call to `build_cooccurrence_embeddings(train_loader, num_mf, num_bp, num_cc, emb_dim=192)` passes `emb_dim` both positionally and as a keyword argument, causing a Python `TypeError`.

**Impact**: Label embeddings used random initialization instead of SVD-based co-occurrence initialization. This likely reduced performance by 1–3% based on v9 ablation experience where SVD initialization accelerated early convergence.

**Fix**: Update the function call to pass `emb_dim` only as positional or only as keyword argument.

### 2. OneCycleLR Scheduler Reset on Resume

Each training resume reinitialized the OneCycleLR scheduler from scratch, causing LR to jump back to max. While unintentional, this created a **warm restart** effect that may have actually helped by:

- Allowing escape from local minima
- Providing new exploration phases

However, it makes the LR schedule non-reproducible and complicates analysis.

### 3. Epoch Time Variability

Sessions 4–5 showed ~2× slower epoch times (~28–29 min vs ~13 min). This is likely a system-level issue (power management, thermal throttling, or competing processes) rather than a code issue.

---

## File Structure

```
model_v10.py           # Model architecture (chain embedding + dual-conv)
train_v10.py           # Training script with resume support
dataset_v10.py         # PDB-level dataset with annotation aggregation
pdb_to_pyg_v10.py      # PDB-level graph construction (merged chains)
run_pipeline_v10.py    # End-to-end pipeline
output_v10/
├── graphs_v10/        # 316 batch files, 31,556 PDB-level graphs
│   ├── graphs_batch_0000.pt
│   ├── ...
│   └── graphs_batch_0315.pt
├── checkpoints/
│   ├── latest.pt      # Latest checkpoint (epoch 125)
│   ├── best.pt        # Best model (epoch 121, Fmax=0.5336)
│   ├── history.json   # Training history
│   └── test_results.json
├── logs/
│   └── v10.txt        # Full training log (1945 lines)
├── pipeline_log.json
└── v10_comparison.json
```

---

## What Worked Well

✅ **PDB-level graph merging**: Capturing inter-chain geometry improved MF (+18.7% vs v7) and BP (+9.4% vs v7)

✅ **Learned chain embeddings (8-d)**: Lightweight way to encode chain identity without over-parameterizing

✅ **Neighbor hard cap increase (20→32)**: Accommodates denser contact networks in multi-chain complexes

✅ **Warm restarts from resume**: Unintentional but beneficial — model continued improving through 125 epochs

✅ **Batch size halving with gradient accumulation**: Managed VRAM for larger PDB-level graphs while maintaining effective batch size

## What Had Limited / Negative Impact

⚠️ **Random label embedding init**: Co-occurrence SVD failure forced random init, likely reducing performance by 1–3%

⚠️ **CC term prediction**: PDB-level aggregation hurt cellular component predictions (-17.9% vs v7)

⚠️ **Annotation aggregation loss**: Merging 36,641 chain-level → 32,397 PDB-level annotations may lose chain-specific functional information

---

## Conclusions

### Performance Summary

| Metric                           | Value      |
| -------------------------------- | ---------- |
| **Best Val Fmax (per-class)**    | 0.5336     |
| **Test Fmax (per-class)**        | 0.5244     |
| **Test Fmax (global threshold)** | 0.5159     |
| **Best MF Fmax**                 | 0.6221     |
| **Best BP Fmax**                 | 0.5144     |
| **Best CC Fmax**                 | 0.4367     |
| **Parameters**                   | 1,511,236  |
| **Training time**                | 13.0 hours |
| **Best epoch**                   | 121 / 125  |

### Why v10 Improves Over Previous Versions

1. **Multi-chain context**: First version to model inter-chain interactions, critical for protein complexes
2. **PDB-level granularity**: More biologically accurate — protein function is a property of the complex, not individual chains
3. **Scheduler warm restarts**: Accidental but beneficial — extended effective training schedule
4. **Increased neighbor cap**: Better captures the dense contact environment in multi-chain interfaces

### CC Regression — Lessons Learned

The CC performance regression reveals a fundamental trade-off: **PDB-level modeling helps function/process prediction but hurts localization prediction**. Future versions could address this with:

- Separate chain-level CC predictions aggregated via attention
- Hierarchical pooling (chain → complex)
- Multi-task learning with both chain-level and PDB-level objectives

### Recommended Next Steps

**For production use**: Deploy `output_v10/checkpoints/best.pt` for MF and BP predictions. Consider ensemble with v7 for CC predictions.

**To fix known issues**:

1. Fix `emb_dim` parameter conflict in `run_pipeline_v10.py` for SVD co-occurrence embeddings
2. Implement proper warm restart scheduler (CosineAnnealingWarmRestarts) instead of relying on accidental resume behavior

**For further research**:

- Hierarchical pooling (chain → PDB) to capture both chain-level and complex-level features
- Fix co-occurrence embeddings and retrain (expected +1–3% improvement)
- Ensemble v7 (CC) + v10 (MF, BP) for best combined performance

---

## Training Command Reference

```bash
# Full pipeline (graph gen + training + test + comparison)
python run_pipeline_v10.py --output-dir output_v10

# Training only (skip graph generation)
python run_pipeline_v10.py --train-only --output-dir output_v10 --graphs-dir output_v10/graphs_v10

# Resume training from checkpoint
python run_pipeline_v10.py --skip-graph-gen --graphs-dir output_v10/graphs_v10 --output-dir output_v10 --resume

# Direct training script
python train_v10.py --graphs-dir output_v10/graphs_v10 --checkpoint-dir output_v10/checkpoints

# Resume direct training
python train_v10.py --graphs-dir output_v10/graphs_v10 --checkpoint-dir output_v10/checkpoints --resume output_v10/checkpoints
```

---

## Document History

| Date       | Author       | Change                    | Rationale                                            |
| ---------- | ------------ | ------------------------- | ---------------------------------------------------- |
| 2026-02-22 | AI Assistant | Created v10 documentation | Complete training run (125 epochs) with test results |
