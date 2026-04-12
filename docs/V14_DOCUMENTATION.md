# V14 Documentation: GO Label Graph Refinement

## 1. Architecture Explanation

v14 adds a **GO Label Graph Refinement** module on top of the existing v13 protein function prediction system. The key insight: v13 predicts each GO term mostly independently (via per-ontology cosine-similarity heads). The GO DAG structure — child→parent relationships within MF, BP, CC — is only used as a soft loss signal and post-hoc propagation. **v14 directly performs label-to-label message passing** on the GO DAG to refine predictions before output.

### What Stays the Same (v13 Backbone)

- Chain embedding (8-d) + Node features (40-d) → 48-d input
- ESM2 Gated Fusion (from v11): `hidden = sigmoid(W_gate · h) · W_esm(emb) + (1 - gate) · h`
- DualConvBlock × 4 (GCN + GATv2 per block, with BatchNorm + LayerNorm + residual)
- Two-branch pooling: Residue-level (triple pool) + Chain-Aware hierarchical pooling (v13)
- CC context cross-attention between residue/chain branches (v13)
- LabelEmbeddingHead per ontology (cosine similarity + learnable bias + temperature)

### What's New (v14 Addition)

After v13 produces initial logits `(MF_init, BP_init, CC_init)`:

1. **Concatenate** all logits: `logits_init ∈ R[B × K_total]` where K_total = n_mf + n_bp + n_cc (~2752)
2. **Label features**: `label_features = label_emb + proj(logits_init)`, shape `[B, K_total, d_label]`
3. **GO Graph GCN**: 2 layers of GCNConv with LayerNorm, GELU, dropout, and residual connections
4. **Logit deltas**: `logit_delta = output_proj(label_features_refined)`, shape `[B, K_total]`
5. **Gated residual**: `logits_refined = logits_init + sigmoid(gate) * logit_delta`
6. **Split** back to per-ontology: `(MF_refined, BP_refined, CC_refined)`

The **gate is initialized to 0.0** so `sigmoid(0) = 0.5` and the initial delta weights are small, meaning early training behavior is close to v13. As training progresses, the network learns how much refinement to apply.

---

## 2. Architecture Diagram

```
┌═══════════════════════════════════════════════════════════════════════════════┐
│                        PROTEIN GNN v14 ARCHITECTURE                          │
│═════════════════════════════════════════════════════════════════════════════════│
│                                                                               │
│  INPUT: PDB Graph (nodes=residues, edges=contacts+seq) + ESM2 embeddings     │
│                                                                               │
│  ┌─────────────────────────── v13 BACKBONE ──────────────────────────────┐    │
│  │                                                                       │    │
│  │  Residue Features (40d) ─┬── chain_emb(8d) ──→ Cat(48d)              │    │
│  │                          │                        │                   │    │
│  │  ESM2 (1280d) ──────────┘    NodeEncoder → 192d   │                   │    │
│  │                               │                    │                   │    │
│  │                          ┌────▼────┐               │                   │    │
│  │                          │ ESM Gated│               │                   │    │
│  │                          │ Fusion   │←──────────────┘                   │    │
│  │                          └────┬────┘                                    │    │
│  │                               │ 192d                                    │    │
│  │                          ┌────▼────────────────┐                        │    │
│  │                          │ DualConvBlock × 4    │                        │    │
│  │                          │  GCN → BN → GELU    │                        │    │
│  │                          │  GATv2 → LN → GELU  │                        │    │
│  │                          │  + Residual          │                        │    │
│  │                          └────┬────────────────┘                        │    │
│  │                               │ 192d                                    │    │
│  │                    ┌──────────┴──────────┐                              │    │
│  │                    ▼                      ▼                              │    │
│  │           Residue Branch          Chain Branch                           │    │
│  │           (Triple Pool)      (ChainAttentionPool                        │    │
│  │           sum+mean+max         + ProteinChainPool)                      │    │
│  │                │ 576d              │ 384d                                │    │
│  │                └──────┬────────────┘                                     │    │
│  │                       ▼                                                  │    │
│  │               CC Cross-Attention                                         │    │
│  │               (residue ↔ chain)                                         │    │
│  │                       │ 960d                                             │    │
│  │                       ▼                                                  │    │
│  │           ┌───────────┼───────────┐                                     │    │
│  │           ▼           ▼           ▼                                      │    │
│  │     LabelEmbed   LabelEmbed   LabelEmbed                                │    │
│  │     Head (MF)    Head (BP)    Head (CC)                                  │    │
│  │        │             │            │                                      │    │
│  │        ▼             ▼            ▼                                      │    │
│  │    MF_init       BP_init      CC_init       ← INITIAL LOGITS            │    │
│  └────│─────────────│────────────│──────────────────────────────────────┘    │
│       │             │            │                                           │
│  ┌────▼─────────────▼────────────▼─────── v14 LABEL GRAPH REFINEMENT ──┐    │
│  │                                                                      │    │
│  │  Concatenate: logits_init ∈ R[B × 2752]                             │    │
│  │       │                                                              │    │
│  │       ▼                                                              │    │
│  │  label_emb (2752 × 64) + logit_proj(logits)                         │    │
│  │  = label_features ∈ R[B × 2752 × 64]                                │    │
│  │       │                                                              │    │
│  │       ▼                                                              │    │
│  │  ┌──────────────────────────────────┐                                │    │
│  │  │  GCN Layer 1 on GO DAG           │ (child → parent edges)         │    │
│  │  │  LayerNorm → GELU → Dropout      │                                │    │
│  │  │  + Residual                       │                                │    │
│  │  ├──────────────────────────────────┤                                │    │
│  │  │  GCN Layer 2 on GO DAG           │                                │    │
│  │  │  LayerNorm → GELU → Dropout      │                                │    │
│  │  │  + Residual                       │                                │    │
│  │  └──────────┬───────────────────────┘                                │    │
│  │             │                                                        │    │
│  │             ▼                                                        │    │
│  │  output_proj: 64 → 32 → 1  per label                                │    │
│  │  = logit_delta ∈ R[B × 2752]                                        │    │
│  │             │                                                        │    │
│  │             ▼                                                        │    │
│  │  logits_refined = logits_init + sigmoid(gate) × logit_delta          │    │
│  │             │                     (gate init = 0.0)                  │    │
│  │             ▼                                                        │    │
│  │  Split: MF_refined, BP_refined, CC_refined                           │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  OUTPUT: (mf_logits, bp_logits, cc_logits)  refined by label graph       │
│                                                                          │
└══════════════════════════════════════════════════════════════════════════════┘
```

### GO Label Graph Structure

```
MF Ontology (489 nodes)          BP Ontology (1943 nodes)       CC Ontology (320 nodes)
┌───────────────────┐          ┌────────────────────┐          ┌──────────────────┐
│  GO:0003674       │          │  GO:0008150         │          │  GO:0005575      │
│  (root MF)        │          │  (root BP)          │          │  (root CC)       │
│    ├── child_1    │          │    ├── child_1      │          │    ├── child_1   │
│    │   └── ...    │          │    │   └── ...      │          │    │   └── ...   │
│    ├── child_2    │          │    ├── child_2      │          │    ├── child_2   │
│    │   └── ...    │          │    │   └── ...      │          │    │   └── ...   │
│    └── ...        │          │    └── ...          │          │    └── ...       │
└───────────────────┘          └────────────────────┘          └──────────────────┘
 Indices: [0, 489)              Indices: [489, 2432)            Indices: [2432, 2752)

Edges: Directed child → parent within each ontology (NO cross-ontology edges)
Built via: GOHierarchy.get_edges() with BFS gap-bridging
```

---

## 3. Forward Pass Pseudocode

```python
def forward(protein_graph, esm2_features, chain_ids, go_edge_index):
    # ═══ v13 Backbone (unchanged) ═══

    # 1. Node encoding
    x = node_encoder(concat(residue_features_40d, chain_emb_8d))  # → [N, 192]

    # 2. ESM2 fusion (if available)
    gate = sigmoid(W_gate(x))
    x = gate * W_esm(esm2_features) + (1 - gate) * x             # → [N, 192]

    # 3. Message passing (protein structure graph)
    for block in dual_conv_blocks:  # × 4
        x_gcn = BatchNorm(GCN(x, edge_index, edge_attr))
        x_gat = LayerNorm(GATv2(x_gcn, edge_index, edge_attr))
        x = x + dropout(gelu(x_gat))                              # → [N, 192]

    # 4. Two-branch pooling
    # Branch A: Residue-level triple pool
    h_res = concat(sum_pool(x), mean_pool(x), max_pool(x))       # → [B, 576]

    # Branch B: Chain-aware hierarchical pool (v13)
    h_chain = chain_attention_pool(x, chain_ids)                  # → [B, 384]
    h_chain = protein_chain_pool(h_chain)

    # 5. CC cross-attention fusion
    h_combined = cc_cross_attention(h_res, h_chain)               # → [B, 960]

    # 6. Per-ontology prediction heads
    MF_init = label_embedding_head_mf(h_combined)                 # → [B, 489]
    BP_init = label_embedding_head_bp(h_combined)                 # → [B, 1943]
    CC_init = label_embedding_head_cc(h_combined)                 # → [B, 320]

    # ═══ v14 Label Graph Refinement (NEW) ═══

    if use_label_graph and go_edge_index is not None:
        # 7. Concatenate initial logits
        logits_init = concat(MF_init, BP_init, CC_init)           # → [B, 2752]

        # 8. Build label features (embedding + logit conditioning)
        logit_feat = logit_proj(logits_init.unsqueeze(-1))        # → [B, 2752, 64]
        label_feat = label_emb + logit_feat                       # → [B, 2752, 64]

        # 9. Reshape for batched GCN
        h = label_feat.reshape(B * 2752, 64)
        batched_edges = replicate_edges(go_edge_index, B)         # [2, B*E]

        # 10. GCN message passing on GO DAG (2 layers)
        for gcn_layer, norm in gcn_layers:
            h_res = h
            h = gcn_layer(h, batched_edges)
            h = gelu(norm(h)) + h_res                             # residual

        # 11. Compute logit deltas
        logit_delta = output_proj(h).reshape(B, 2752)             # → [B, 2752]

        # 12. Gated residual
        gate = sigmoid(refine_gate)                               # scalar (init 0.0)
        logits_refined = logits_init + gate * logit_delta

        # 13. Split back
        MF_out = logits_refined[:, :489]
        BP_out = logits_refined[:, 489:2432]
        CC_out = logits_refined[:, 2432:]
    else:
        MF_out, BP_out, CC_out = MF_init, BP_init, CC_init

    return MF_out, BP_out, CC_out
```

---

## 4. Hyperparameters

| Hyperparameter              | Value                               | Rationale                                                                    |
| --------------------------- | ----------------------------------- | ---------------------------------------------------------------------------- |
| `d_label` (label graph dim) | 64                                  | Lightweight; GO relationships are structural, not high-dimensional           |
| `n_gcn_layers`              | 2                                   | 2-hop neighborhood covers parent + grandparent in GO DAG                     |
| `label_graph_dropout`       | 0.1                                 | Light regularization for the small label graph                               |
| `gate_init`                 | 0.0                                 | `sigmoid(0) = 0.5` → starts with moderate refinement, allowing gradient flow |
| `logit_proj`                | Linear(1→64) + GELU                 | Maps scalar logit to label feature space                                     |
| `output_proj`               | Linear(64→32) + GELU + Linear(32→1) | Two-layer MLP for expressiveness                                             |
| `label_emb init`            | N(0, 0.02)                          | Small initialization to not dominate logit conditioning                      |
| `hidden_dim` (backbone)     | 192                                 | Inherited from v13 (8GB config)                                              |
| `n_layers` (backbone)       | 4                                   | Inherited from v13 (8GB config)                                              |
| `heads` (backbone)          | 6                                   | Inherited from v13 (8GB config)                                              |
| `lr`                        | 5e-4                                | Same as v13 (Adam with weight decay 0.01)                                    |
| `hier_weight`               | 0.05                                | Same as v13 (hierarchical consistency loss)                                  |
| `batch_size`                | 16                                  | Effective with accum_steps=1 on 8GB                                          |
| `early_stopping`            | 20 epochs                           | Same as v13                                                                  |

### Ablation Flags

| Flag               | Effect                                                         |
| ------------------ | -------------------------------------------------------------- |
| `--no-label-graph` | Disables GOLabelGraphRefinement → identical to v13             |
| `--no-chain-pool`  | Disables chain-aware pooling → equivalent to v12 + label graph |
| `--no-hier-loss`   | Disables HierarchicalConsistencyLoss → propagation only        |
| `--no-propagation` | Disables AncestorPropagator → hier-loss only                   |

---

## 5. Computational Complexity Analysis

### Parameter Count

| Component                             | Parameters     | % of Total |
| ------------------------------------- | -------------- | ---------- |
| v13 Backbone (total)                  | ~2,270,000     | 86.3%      |
| &nbsp;&nbsp;Node encoder              | ~10,000        | 0.4%       |
| &nbsp;&nbsp;ESM2 fusion               | ~250,000       | 9.5%       |
| &nbsp;&nbsp;DualConvBlock × 4         | ~900,000       | 34.2%      |
| &nbsp;&nbsp;Chain pool + CC attention | ~400,000       | 15.2%      |
| &nbsp;&nbsp;Label embedding heads     | ~700,000       | 26.6%      |
| **v14 Label Graph (total)**           | **~360,000**   | **13.7%**  |
| &nbsp;&nbsp;label_emb (2752 × 64)     | 176,128        | 6.7%       |
| &nbsp;&nbsp;logit_proj (1 → 64)       | 128            | <0.1%      |
| &nbsp;&nbsp;GCN layer 1 (64 → 64)     | 4,160          | 0.2%       |
| &nbsp;&nbsp;GCN layer 2 (64 → 64)     | 4,160          | 0.2%       |
| &nbsp;&nbsp;LayerNorm × 2             | 256            | <0.1%      |
| &nbsp;&nbsp;output_proj (64→32→1)     | 2,113          | <0.1%      |
| &nbsp;&nbsp;refine_gate (scalar)      | 1              | <0.1%      |
| **v14 Total**                         | **~2,630,000** | **100%**   |

### Memory Usage (8GB RTX 4060)

| Component              | Memory      | Notes                                |
| ---------------------- | ----------- | ------------------------------------ |
| Model parameters       | ~10.0 MB    | 2.63M × 4 bytes                      |
| Protein graph forward  | ~2.0 GB     | Same as v13 (batch=16)               |
| Label graph forward    | ~2.7 MB     | B × K × d = 16 × 2752 × 64 × 4 bytes |
| Label graph edges      | ~0.1 MB     | 2 × ~5000 edges × B × 4 bytes        |
| Gradients + optimizer  | ~40 MB      | Adam states for 360K new params      |
| **Total v14 overhead** | **~45 MB**  | Negligible vs v13's ~4GB             |
| **Peak VRAM**          | **~4.5 GB** | Well within 8GB budget               |

### Time Complexity

| Operation                | Complexity             | Wall Time per Batch     |
| ------------------------ | ---------------------- | ----------------------- |
| v13 backbone forward     | O(N × L × H²)          | ~95% of total           |
| Label graph: logit_proj  | O(B × K × d)           | <1ms                    |
| Label graph: GCN × 2     | O(B × E × d)           | ~2ms                    |
| Label graph: output_proj | O(B × K × d)           | <1ms                    |
| **Label graph total**    | **O(B × (K×d + E×d))** | **~3ms (~3% overhead)** |

Where: N = residues (~200-800), L = backbone layers (4), H = hidden (192), K = GO terms (2752), E = GO edges (~5000), d = label dim (64), B = batch size (16).

### Theoretical Justification

The GO DAG encodes ontological relationships (is_a, part_of) between GO terms. By running GCN message passing on this graph:

- **Parent consistency**: When a child term is predicted positive, information propagates to parents, encouraging consistent hierarchical predictions.
- **Sibling context**: Sibling terms (sharing a parent) indirectly influence each other through shared parents at 2-hop distance, enabling co-prediction patterns.
- **Gated residual**: The sigmoid gate prevents catastrophic forgetting of v13's learned predictions. The network can learn to zero out refinement for well-predicted terms while focusing refinement on uncertain ones.

---

## 6. Experimental Results (Current Run)

The following results are from:

- `output_v14/checkpoints/test_results.json`
- `output_v13/checkpoints/test_results.json`
- `output_v14/v14_comparison.json`

### Run Summary

| Item                     | Value   |
| ------------------------ | ------- |
| Best epoch (v14)         | 67      |
| ESM2 test coverage       | 100%    |
| ESM2 dim                 | 1280    |
| Chain-aware pooling      | Enabled |
| Label graph refinement   | Enabled |
| Learned label-graph gate | 0.5286  |

### v14 Test Metrics

| Ontology | Fmax Global | Fmax Per-Class (Raw) | Fmax Per-Class (Propagated) | Micro-AUPRC |
| -------- | ----------: | -------------------: | --------------------------: | ----------: |
| MF       |      0.7718 |               0.7690 |                      0.7639 |      0.7909 |
| BP       |      0.5630 |               0.6653 |                      0.6580 |      0.5391 |
| CC       |      0.5088 |               0.5617 |                      0.5617 |      0.4511 |
| Combined |      0.6145 |               0.6653 |                      0.6612 |           - |

### Comparison vs v13

| Metric                     |    v13 |    v14 | Delta (v14 - v13) |
| -------------------------- | -----: | -----: | ----------------: |
| MF Fmax (propagated)       | 0.7696 | 0.7639 |           -0.0058 |
| BP Fmax (propagated)       | 0.6707 | 0.6580 |           -0.0127 |
| CC Fmax (propagated)       | 0.5653 | 0.5617 |           -0.0036 |
| Combined Fmax (best)       | 0.6710 | 0.6653 |           -0.0057 |
| Combined Fmax (propagated) | 0.6685 | 0.6612 |           -0.0073 |

### Observations

- On this run, v14 did not outperform v13 on the primary Fmax metrics.
- Propagation slightly decreased the combined score for v14 (`0.6653 -> 0.6612`), while the model kept full ESM2 coverage.
- The learned refinement gate converged to ~0.53, indicating the label graph branch remained active rather than collapsing to zero.
- This suggests the current v14 setup is functioning, but needs hyperparameter tuning to convert label-graph refinement into net accuracy gains.

### Suggested Follow-up Tuning (Accuracy-Focused)

- Reduce refinement strength early in training by initializing gate lower (e.g., -1.5 to -2.0 before sigmoid).
- Sweep `label_graph_dim` in {32, 64, 96} and `label_graph_layers` in {1, 2}.
- Lower label-graph dropout to 0.05 for MF/BP-heavy runs, keep 0.1 for general runs.
- Evaluate with and without post-hoc ancestor propagation for model selection (not only reporting).

---

## 7. Usage

### Full Training Pipeline

```bash
python run_pipeline_v14.py --output-dir output_v14 --graphs-dir output_v10/graphs_v10
```

### Resume Training

```bash
python run_pipeline_v14.py --output-dir output_v14 --graphs-dir output_v10/graphs_v10 --resume
```

### Test Only

```bash
python run_pipeline_v14.py --test-only --output-dir output_v14 --graphs-dir output_v10/graphs_v10
```

### Ablation: No Label Graph (v13 equivalent)

```bash
python run_pipeline_v14.py --no-label-graph --output-dir output_v14_no_lg
```

### Ablation: No Chain Pool (v12 + label graph)

```bash
python run_pipeline_v14.py --no-chain-pool --output-dir output_v14_no_chain
```

### Train Script Directly

```bash
python train_v14.py --graphs-dir output_v10/graphs_v10 --no-label-graph  # ablation
python train_v14.py --graphs-dir output_v10/graphs_v10 --label-graph-dim 128  # wider
```

### Key Files

| File                        | Purpose                                               |
| --------------------------- | ----------------------------------------------------- |
| `model_v14.py`              | GOLabelGraphRefinement module + ProteinGNNv14 wrapper |
| `train_v14.py`              | TrainerV14 with GO edge_index registration            |
| `run_pipeline_v14.py`       | Full pipeline orchestrator (Steps 0-3)                |
| `docs/V14_DOCUMENTATION.md` | This document                                         |
