# v7 Documentation - Vector Geometric Edge Features

## Overview

v7 is an experimental version that enriches edge representations with geometric information to better capture 3D structural relationships in proteins. Unlike v5 which used pretrained ESM-2 embeddings, v7 maintains the learnable embedding approach from v6 while enhancing the edge features.

## Key Innovation

**Problem**: Standard GNNs use scalar distances as edge features, losing directional information.

**Solution**: v7 adds:
1. **Direction vectors** (3D unit vectors): Encode relative spatial orientation
2. **Angle statistics**: Capture local geometric environment at each node

## Edge Feature Specification

### v7 Edge Features (6-dimensional)

| Index | Feature | Description | Computation |
|-------|---------|-------------|-------------|
| 0 | distance | Normalized Euclidean distance | `d / cutoff` |
| 1 | direction_x | X component of unit direction vector | `(x2-x1) / ||p2-p1||` |
| 2 | direction_y | Y component of unit direction vector | `(y2-y1) / ||p2-p1||` |
| 3 | direction_z | Z component of unit direction vector | `(z2-z1) / ||p2-p1||` |
| 4 | angle_mean | Mean angle at source node (normalized) | `mean(angles) / π` |
| 5 | angle_std | Std of angles at source node (normalized) | `std(angles) / π` |

### Comparison with Previous Versions

| Version | Edge Features | Description |
|---------|--------------|-------------|
| v2 | 1-dim | Scalar distance only |
| v6 | 1-dim | Scalar distance (same as v2) |
| **v7** | **6-dim** | **Distance + direction + angles** |

## Architecture

### GeometricEdgeEncoder

```python
class GeometricEdgeEncoder(nn.Module):
    """
    Encodes 6-dim raw edge features to 32-dim.
    
    Processing:
    1. RBF expansion for distance (1 → 16 dims)
    2. Concatenate with direction (3) and angles (2)
    3. MLP: 21 → 32 → 32
    """
```

### Model Architecture (Unchanged from v6)

```
Input: Node features (amino acid indices) + Edge features (6-dim)
  ↓
LearnableResidueEmbedding: 20 → 64 → 128
  ↓
GeometricEdgeEncoder: 6 → 32
  ↓
GINEConv Layer 1: 128 → 128 (with 32-dim edge features)
  ↓
GINEConv Layer 2: 128 → 128
  ↓
GINEConv Layer 3: 128 → 128
  ↓
Global Mean Pooling
  ↓
Prediction Heads (MF, BP, CC)
```

## Mathematical Details

### Direction Vector Computation

For an edge from node $i$ to node $j$ with positions $\mathbf{p}_i$ and $\mathbf{p}_j$:

$$\mathbf{d}_{ij} = \frac{\mathbf{p}_j - \mathbf{p}_i}{||\mathbf{p}_j - \mathbf{p}_i||}$$

### Angle Computation

For edges $(i, j)$ and $(i, k)$ sharing source node $i$:

$$\theta_{jk} = \arccos\left(\frac{\mathbf{d}_{ij} \cdot \mathbf{d}_{ik}}{||\mathbf{d}_{ij}|| \cdot ||\mathbf{d}_{ik}||}\right)$$

### Local Angle Statistics

For node $i$ with neighbors $\mathcal{N}(i)$:

$$\mu_i = \frac{1}{|\Theta_i|} \sum_{\theta \in \Theta_i} \theta$$

$$\sigma_i = \sqrt{\frac{1}{|\Theta_i|} \sum_{\theta \in \Theta_i} (\theta - \mu_i)^2}$$

where $\Theta_i = \{\theta_{jk} : j, k \in \mathcal{N}(i), j < k\}$

### RBF Expansion

Distance is expanded using Gaussian radial basis functions:

$$\text{RBF}(d) = \exp\left(-\gamma(d - \mu_k)^2\right), \quad k = 1, ..., K$$

with $K=16$ centers uniformly distributed in $[0, 1]$.

## Files

| File | Purpose |
|------|---------|
| `pdb_to_pyg_v7.py` | Graph generation with geometric edge features |
| `model_v7.py` | Model with GeometricEdgeEncoder |
| `train_v7.py` | Training script |
| `run_pipeline_v7.py` | Pipeline orchestrator |

## Usage

### Full Pipeline

```bash
python run_pipeline_v7.py --pdb-dir output/pdbs_subset --output-dir output_v7
```

### Skip Graph Generation (use existing)

```bash
python run_pipeline_v7.py --skip-graph-gen --output-dir output_v7
```

### Test and Compare Only

```bash
python run_pipeline_v7.py --test-only --output-dir output_v7
```

### Direct Training

```bash
python train_v7.py --graphs-dir output_v7/graphs_v7 --checkpoint-dir output_v7/checkpoints
```

### Compare Results

```bash
python train_v7.py --compare --checkpoint-dir output_v7/checkpoints
```

## Training Protocol

**IDENTICAL to v6** (controlled experiment):

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 0.01 |
| Batch Size | 4 |
| Gradient Accumulation | 8 |
| Effective Batch | 32 |
| Early Stopping Patience | 20 |
| Scheduler | ReduceLROnPlateau (patience=5) |

## Hypothesis

**Main Hypothesis**: Direction vectors and angle statistics provide valuable geometric information that helps the GNN understand 3D protein structure better than scalar distances alone.

**Expected Benefits**:
1. Better capture of local geometry (e.g., secondary structure patterns)
2. Improved discrimination between structurally similar but functionally different proteins
3. More robust representations without expensive equivariant architectures

## Constraints

The following constraints are enforced to ensure a fair comparison:

| Constraint | Rationale |
|------------|-----------|
| ❌ NO pretrained embeddings | Test pure geometric contribution |
| ❌ NO architecture changes | Isolate edge feature effect |
| ❌ NO hyperparameter changes | Fair comparison with v6 |
| ❌ NO SE(3)-equivariant GNNs | Keep computational cost low |
| ✅ Only edge features augmented | Single variable experiment |

## Expected Output Structure

```
output_v7/
├── graphs_v7/
│   ├── graph_index.json
│   └── graphs_batch_*.pt
├── checkpoints/
│   ├── best.pt
│   ├── latest.pt
│   ├── history.json
│   ├── test_results.json
│   └── learned_embeddings.pt
├── logs/
│   └── train_v7_*.txt
├── pipeline_log.json
└── v7_comparison_report.json
```

## Success Criteria

| Metric | Threshold | Description |
|--------|-----------|-------------|
| MF Fmax | +1% vs v6 | Significant improvement |
| Combined Fmax | +0.5% vs v6 | Consistent improvement |
| All ontologies | ≥ v6 | No regression |

## Troubleshooting

### OOM Errors
- Reduce `--batch-size` (default: 4)
- Increase gradient accumulation

### Slow Graph Generation
- Reduce `--workers` if CPU-bound
- Increase `--workers` if I/O-bound

### NaN Loss
- Check for disconnected graphs
- Verify edge features are finite

## References

- **Direction Vectors**: Inspired by SE(3)-Transformer and E(n)-GNN
- **RBF Expansion**: Common in molecular modeling (SchNet, DimeNet)
- **Angle Features**: Adapted from GemNet and PaiNN

---
*Generated: v7 Experiment Documentation*
