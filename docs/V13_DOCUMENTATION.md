# v13 Architecture Documentation

## Executive Summary

**Status**: ✅ Complete and validated  
**Run Command**: `python run_pipeline_v13.py --output-dir output_v13 --graphs-dir output_v10/graphs_v10`  
**Best Validation Performance**: **0.6821** Fmax (per-class, raw) @ epoch 94  
**Test Performance (raw)**: **0.6710** combined Fmax (per-class)  
**Test Performance (propagated)**: **0.6685** combined Fmax (per-class)  
**Delta vs v12 (raw)**: **+0.0148** (0.6562 → 0.6710)  
**Delta vs v12 (propagated)**: **+0.0185** (0.6500 → 0.6685)  
**Training Time**: ~18.2h on RTX 4060 Laptop 8GB (100 epochs)  
**Parameters**: 2,276,359 (+444,866 / +24.3% over v11/v12)  

v13 adds **hierarchical chain-aware pooling** on top of v12:

1. **ChainAttentionPool**: gated attention over residues within each chain
2. **ProteinChainPool**: gated attention over chains within each protein
3. **CCContextAttention**: cross-attention from protein embedding to chain embeddings for the CC head
4. **Two-branch fusion**: residue-level and chain-level pooling merged via concatenation

All v12 features (hierarchy loss, ancestor propagation, co-occurrence regularization) are preserved.

---

## Key Architectural Differences: v12 vs v13

| Component | **v12** | **v13** |
| --- | --- | --- |
| Base model | ProteinGNNv11 | ProteinGNNv13 |
| Graphs | v10 merged multi-chain graphs | Same |
| ESM2 | Gated per-residue fusion | Same |
| GNN blocks | DualConvBlock (GCN + GATv2) × 4 | Same |
| Residue pooling | Gated Attn + Mean + Max → fuse | Same (Branch 1) |
| **Chain pooling** | ❌ | ✅ ChainAttentionPool + ProteinChainPool (Branch 2) |
| **CC cross-attention** | ❌ | ✅ CCContextAttention (protein × chains) |
| Protein embedding dim | hidden (192) | 2 × hidden (384) for MF/BP; 3 × hidden (576) for CC |
| Label heads | LabelEmbeddingHead | Same (with wider input) |
| GO hierarchy loss | ✅ | ✅ (inherited from v12) |
| Ancestor propagation | ✅ | ✅ (inherited from v12) |
| Co-occurrence reg. | ✅ | ✅ (inherited from v12) |
| **Ablation toggle** | — | `--no-chain-pool` disables Branch 2 (= v11 architecture) |

---

## v13 Additions in Detail

### 1) Two-Branch Pooling Architecture

After the shared GNN backbone produces residue-level embeddings $h \in \mathbb{R}^{N \times d}$, v13 applies two parallel pooling branches:

```
                       h (residue embeddings)
                      ┌──────────┴──────────┐
              Branch 1 (existing)     Branch 2 (NEW)
              ┌──────────────┐        ┌──────────────┐
              │ GatedAttnPool│        │ChainAttnPool │
              │ + MeanPool   │        │ (per chain)  │
              │ + MaxPool    │        └──────┬───────┘
              │ → PoolFuse   │          chain_embs
              └──────┬───────┘        ┌──────┴───────┐
           protein_residue_emb        │ProtChainPool │
                [B, 192]              │ (per protein)│
                     │                └──────┬───────┘
                     │             protein_chain_emb
                     │                  [B, 192]
                     └─────────┬─────────┘
                          concat
                      protein_emb
                       [B, 384]
                    ┌─────┼─────┐
                   MF    BP    CC
                  head   head  head
                                │
                         ┌──────┴───────┐
                         │CCContextAttn │
                         │(protein×chains)│
                         └──────┬───────┘
                         cc_input [B, 576]
```

### 2) ChainAttentionPool

Gated attention pooling of residues within each chain:

$$
\text{chain\_emb}_c = \sum_{i \in c} \alpha_i \cdot g(h_i) \cdot h_i
$$

where:
- $\alpha_i = \text{softmax}_{j \in c}(W_a \cdot h_j)$ — per-chain attention weights
- $g(h_i) = \sigma(W_g \cdot h_i)$ — gating function

This preserves chain identity that global pooling discards.

### 3) ProteinChainPool

Same gated attention mechanism applied over chain embeddings to produce a single protein-level vector:

$$
\text{protein\_chain\_emb}_p = \sum_{c \in p} \beta_c \cdot g(\text{chain\_emb}_c) \cdot \text{chain\_emb}_c
$$

Learns which chains carry the most predictive signal for each protein.

### 4) CCContextAttention

Cross-attention specifically for the Cellular Component head:

$$
Q = W_q \cdot \text{protein\_emb}, \quad K = W_k \cdot \text{chain\_emb}_c, \quad V = W_v \cdot \text{chain\_emb}_c
$$

$$
\text{cc\_context}_p = \sum_{c \in p} \text{softmax}\left(\frac{Q \cdot K}{\sqrt{d}}\right)_c \cdot V_c
$$

This lets the CC head dynamically attend to the most localization-informative chains (e.g., transmembrane vs. soluble subunits). The CC head input becomes:

$$
\text{cc\_input} = [\text{protein\_emb} \| \text{cc\_context}] \in \mathbb{R}^{3 \times \text{hidden}}
$$

### 5) Chain Index Mapping

Chain-to-graph mapping is built from `(batch, chain_idx)` pairs:

```python
pair = batch * max_chains + chain_idx.clamp(0, max_chains - 1)
unique_pairs, chain_batch = torch.unique(pair, return_inverse=True)
chain_to_graph = unique_pairs // max_chains
```

This produces consecutive chain indices compatible with PyG's batched graph structure.

---

## Parameter Breakdown

| Module | Parameters | % of Total |
| --- | ---: | ---: |
| chain_embedding | 512 | 0.0% |
| node_encoder | 9,792 | 0.4% |
| esm_fusion | 320,257 | 14.1% |
| edge_encoder | 1,152 | 0.1% |
| dual_conv_blocks | 596,736 | 26.2% |
| gated_pool (Branch 1) | 37,249 | 1.6% |
| pool_fuse (Branch 1) | 111,168 | 4.9% |
| **chain_attn_pool (Branch 2)** | **37,249** | **1.6%** |
| **protein_chain_pool (Branch 2)** | **37,249** | **1.6%** |
| **chain_proj (Branch 2)** | **37,440** | **1.6%** |
| **cc_context_attn** | **185,472** | **8.1%** |
| head_mf | 205,738 | 9.0% |
| head_bp | 486,360 | 21.4% |
| head_cc | 209,985 | 9.2% |
| **Total** | **2,276,359** | **100%** |

v13 delta over v11/v12: **+444,866 parameters** (the bold rows above).

When `use_chain_pool=False`: 1,831,493 parameters (identical to v11).

---

## Training Configuration

| Parameter | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| Parameters | 2,276,359 |
| Batch size | 16 |
| Gradient accumulation | 1 |
| Effective batch | 16 |
| Learning rate | 5e-4 (OneCycleLR) |
| Epochs | 100 |
| Early stopping patience | 20 |
| AMP | Enabled |
| Gradient checkpointing | Enabled |
| Hidden dim | 192 |
| GNN layers | 4 (DualConvBlock: GCN + GATv2) |
| GAT heads | 6 |
| Chain embedding dim | 8 |
| Max chains | 64 |
| ESM2 dim | 1280 |
| Label embeddings | Enabled |
| Hierarchy loss | Enabled (weight=0.05, margin=0.0) |
| Ancestor propagation | Enabled |
| Co-occurrence regularizer | Enabled |
| Chain-aware pooling | Enabled |

### Dataset
- Train: 23,565 graphs
- Val: 2,956 graphs
- Test: 2,935 graphs
- Classes: MF=489, BP=1943, CC=320
- ESM2 test coverage: 100%

---

## Final Test Results (v13)

### Global-threshold Fmax
| Ontology | Fmax | AUPRC |
| --- | ---: | ---: |
| MF | 0.7807 | 0.7916 |
| BP | 0.5752 | 0.5454 |
| CC | 0.5118 | 0.4445 |
| Combined | 0.6225 | — |

### Per-class-threshold Fmax (raw)
| Ontology | Fmax | Precision | Recall |
| --- | ---: | ---: | ---: |
| MF | **0.7749** | 0.7847 | 0.7653 |
| BP | **0.6743** | 0.6940 | 0.6557 |
| CC | **0.5639** | 0.5876 | 0.5420 |
| Combined | **0.6710** | — | — |

### Per-class-threshold Fmax (propagated)
| Ontology | Fmax | Precision | Recall |
| --- | ---: | ---: | ---: |
| MF | 0.7696 | 0.7708 | 0.7684 |
| BP | 0.6707 | 0.6838 | 0.6580 |
| CC | 0.5653 | 0.5802 | 0.5511 |
| Combined | 0.6685 | — | — |

Propagation gain: **-0.0025** (raw is better, consistent with v12 findings).

---

## Comparison with All Previous Versions

| Version | Architecture | MF | BP | CC | Combined |
| --- | --- | ---: | ---: | ---: | ---: |
| v7 | GATv2 baseline | 0.5241 | 0.4703 | 0.5317 | 0.5087 |
| v10 | Multi-chain graphs | 0.6221 | 0.5144 | 0.4367 | 0.5244 |
| v11 | + ESM2 gated fusion | 0.7647 | 0.6508 | 0.5458 | 0.6538 |
| v12 (raw) | + GO-DAG loss/prop | 0.7637 | 0.6507 | 0.5543 | 0.6562 |
| **v13 (raw)** | **+ Chain-aware pooling** | **0.7749** | **0.6743** | **0.5639** | **0.6710** |

### v12 → v13 Deltas

| Ontology | v12 (raw) | v13 (raw) | **Delta** |
| --- | ---: | ---: | ---: |
| MF | 0.7637 | 0.7749 | **+0.0112** |
| BP | 0.6507 | 0.6743 | **+0.0236** |
| CC | 0.5543 | 0.5639 | **+0.0096** |
| Combined | 0.6562 | 0.6710 | **+0.0148** |

### v12 → v13 Deltas (propagated)

| Ontology | v12 (prop) | v13 (prop) | **Delta** |
| --- | ---: | ---: | ---: |
| MF | 0.7585 | 0.7696 | **+0.0111** |
| BP | 0.6454 | 0.6707 | **+0.0253** |
| CC | 0.5460 | 0.5653 | **+0.0193** |
| Combined | 0.6500 | 0.6685 | **+0.0185** |

---

## Training Dynamics Analysis

### Learning Rate Schedule

OneCycleLR (max_lr=5e-4, 100 epochs) with a **cosine restart around epoch 70**:

| Phase | Epochs | LR Range | Behavior |
| --- | --- | --- | --- |
| Warmup | 1–10 | 3.2e-5 → 5e-4 | Rapid Fmax rise (0.19 → 0.52) |
| Peak | 10–14 | 5e-4 | Steady improvement to 0.55 |
| Cosine decay | 14–69 | 5e-4 → 1.3e-4 | Best pre-restart Fmax: 0.6689 (E66) |
| Restart | 70–72 | 3.5e-4 → 5e-4 | Fmax drops to 0.64 (temporary) |
| Second decay | 72–100 | 5e-4 → ~0 | Recovers; best overall: 0.6821 (E94) |

### Overfitting Profile

| Metric | Epoch 28 | Epoch 94 (best) | Epoch 100 |
| --- | ---: | ---: | ---: |
| Train loss | 0.0176 | 0.0059 | 0.0048 |
| Val loss | 0.0252 | 0.0460 | 0.0573 |
| Val Fmax | 0.6021 | 0.6821 | 0.6736 |

Val loss diverges after epoch ~28, but **per-class Fmax continues improving** until epoch 94. This is normal for multi-label classification — the model learns sharper decision boundaries even as calibration degrades.

### ESM2 Gate Convergence

| Epoch | Gate Scale | Bias Mean |
| --- | ---: | ---: |
| 1 | 0.502 | -0.006 |
| 14 | 1.000 | 0.033 |
| 100 | 1.000 | 0.045 |

Scale saturates at 1.0 by epoch 14, indicating the model fully trusts ESM2 features.

### Chain Pool Gate Behavior

| Epoch | chain_gate_bias | protein_gate_bias |
| --- | ---: | ---: |
| 1 | +0.005 | +0.002 |
| 30 | -0.002 | -0.051 |
| 66 | -0.011 | -0.109 |
| 100 | -0.015 | -0.143 |

- **chain_gate_bias** drifts slightly negative: the chain-level attention learns to be selective — not all residues contribute equally to chain representations.
- **protein_gate_bias** goes more negative: the protein-level chain pool learns to modulate itself conservatively, letting residue-level representations dominate for MF/BP while still contributing to CC.

---

## Per-Ontology Analysis

### MF (Molecular Function): 0.7749 (+0.0112 vs v12)
- **Modest gain** from chain pooling. MF annotations describe catalytic/binding activity, which depends primarily on local residue environments.
- The existing residue-level gated pool (Branch 1) already captures this well; the chain branch adds marginal improvement via broader context.

### BP (Biological Process): 0.6743 (+0.0236 vs v12)
- **Largest improvement**. BP annotations describe pathway-level processes that depend on the coordinated function of multiple chains in a complex.
- Chain-level pooling provides the multi-chain context that global residue pooling cannot.

### CC (Cellular Component): 0.5639 (+0.0096 vs v12)
- **Solid but smaller gain** despite the dedicated CC cross-attention module.
- CC remains hardest (fewest labels: 320 vs 1943 BP).
- The CC cross-attention mechanism does help (propagated CC improved +0.019 vs v12), though the raw score difference is smaller because per-class threshold tuning partially compensates without cross-attention.

---

## Resource Usage

| Metric | Value |
| --- | --- |
| Peak VRAM | 1.85–2.11 GB |
| VRAM utilization | 22–26% of 8 GB |
| Epoch time | ~33 min/epoch |
| Total training | 18.2 hours (100 epochs) |
| GPU temp | 53–59°C |
| Model size | ~8.7 MB on disk |

---

## Ablation: `--no-chain-pool`

When `use_chain_pool=False`:
- Branch 2 is entirely disabled
- Protein embedding = residue-level only ([B, 192])
- All heads receive same input dim as v11
- Parameter count = 1,831,493 (identical to v11)
- Architecture is **exactly v11** + v12's training-level features (hierarchy loss, propagation)

```bash
# Run ablation
python run_pipeline_v13.py --no-chain-pool --output-dir output_v13_ablation --graphs-dir output_v10/graphs_v10
```

This ablation isolates the effect of chain-aware pooling from the v12 training enhancements.

---

## Usage

### Full Pipeline
```bash
python run_pipeline_v13.py --output-dir output_v13 --graphs-dir output_v10/graphs_v10
```

### Test Only (using saved checkpoint)
```bash
python run_pipeline_v13.py --test-only --output-dir output_v13 --graphs-dir output_v10/graphs_v10
```

### Comparison Only
```bash
python run_pipeline_v13.py --compare-only --output-dir output_v13 --graphs-dir output_v10/graphs_v10
```

### Resume Training
```bash
python run_pipeline_v13.py --resume --output-dir output_v13 --graphs-dir output_v10/graphs_v10
```

### Direct Training Script
```bash
python train_v13.py --checkpoint-dir output_v13/checkpoints --graphs-dir output_v10/graphs_v10
```

---

## File Inventory

| File | Purpose |
| --- | --- |
| `model_v13.py` | Model definition (ProteinGNNv13, ChainAttentionPool, ProteinChainPool, CCContextAttention) |
| `train_v13.py` | TrainerV13 (extends TrainerV12) |
| `run_pipeline_v13.py` | Full pipeline orchestrator (Steps 0–3) |
| `output_v13/checkpoints/` | Saved model checkpoints |
| `output_v13/checkpoints/test_results.json` | Test results JSON |
| `output_v13/logs/v13.txt` | Full console log |
| `output_v13/pipeline_log.json` | Pipeline metadata |
| `output_v13/v13_comparison.json` | Version comparison data |

---

## Dependencies (imports from earlier versions)

- **model_v11.py**: `GatedAttentionPool`, `DualConvBlock`, `LabelEmbeddingHead`, `ESM2GatedFusion`, constants
- **train_v12.py**: `TrainerV12` (base class for TrainerV13)
- **train_v9.py**: Utility functions
- **dataset_v11.py**: `get_dataloaders_v11()`
- **go_hierarchy.py**: `GOHierarchy`, `HierarchicalConsistencyLoss`, `AncestorPropagator`
- **config.py**: `TrainingConfig`, `MemoryConfig`

---

## Conclusion

v13's hierarchical chain-aware pooling delivers a meaningful **+1.48% combined Fmax** improvement over v12 (raw), with the largest gains in **BP (+2.36%)** where multi-chain context matters most. The architecture adds only 24% more parameters while staying well within 8 GB VRAM limits. The best practical setting is **raw v13 output** (without post-hoc propagation), achieving **0.6710 combined Fmax** — the highest across all versions.
