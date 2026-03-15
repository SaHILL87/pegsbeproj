# Training Pipeline v2 - Baseline Documentation

## Overview

`train_v2.py` represents the **stable baseline** implementation for protein function prediction. This version uses standard training techniques with the StableProteinGNN architecture.

## Architecture

### Model: StableProteinGNN
- **Type:** GINEConv (Graph Isomorphism Network with Edge features)
- **Input:** 20-dimensional one-hot amino acid features
- **Hidden Dimension:** 128
- **Number of Layers:** 3
- **Edge Features:** Distance-based (encoded with RBF expansion)
- **Pooling:** Global mean pooling
- **Output Heads:** Separate prediction heads for MF, BP, CC

### Model Characteristics
- **Parameters:** ~321,599 trainable parameters
- **Memory Complexity:** O(N × hidden_dim + E × edge_dim)
- **No O(N²) operations** - safe for large proteins
- **Depth-limited:** 3 layers to prevent over-smoothing
- **Residual connections** for gradient flow

## Training Configuration

### Loss Function
**Standard BCE (Binary Cross-Entropy with Logits Loss)**
```python
# Equal weighting across ontologies
loss = (loss_mf + loss_bp + loss_cc) / 3
```

### Optimizer Settings
- **Optimizer:** AdamW
- **Learning Rate:** 1e-3 (0.001)
- **Weight Decay:** 1e-4 (0.0001)
- **Scheduler:** ReduceLROnPlateau
  - Factor: 0.5
  - Patience: 5 epochs

### Training Parameters
- **Batch Size:** 4
- **Gradient Accumulation:** 8 steps
- **Effective Batch Size:** 32 graphs
- **Early Stopping Patience:** 15 epochs
- **Gradient Clipping:** 1.0
- **AMP (Mixed Precision):** Disabled by default

### Data Configuration
- **Train/Val/Test Split:** 80% / 10% / 10%
- **Max Nodes per Graph:** 1000
- **Max Edges per Graph:** 20000
- **Random Seed:** 42

## Performance Results

### Baseline Performance (from USAGE.md)

| Ontology | Fmax  | Threshold | AUPRC |
|----------|-------|-----------|-------|
| **MF**   | 0.36  | 0.11      | -     |
| **BP**   | 0.27  | 0.16      | -     |
| **CC**   | 0.36  | 0.11      | -     |
| **Combined** | 0.30 | 0.16  | -     |

### Training Characteristics
- **Epochs Trained:** ~47 (based on checkpoint history)
- **Final Validation Loss:** ~0.056
- **Convergence:** Stable, gradual improvement
- **Memory Usage:** ~0.08-0.09 GB GPU (RTX 4060)

## Key Features

### 1. Edge Feature Integration
- Uses distance information between amino acid residues
- RBF (Radial Basis Function) expansion for smooth encoding
- Edge dimension: 32

### 2. Separate Ontology Heads
- Independent prediction heads for each GO ontology
- MF: 487 classes
- BP: 1941 classes  
- CC: 320 classes

### 3. Memory Efficiency
- Gradient accumulation reduces memory footprint
- Automatic cache clearing every 50 batches
- OOM recovery with batch skipping

### 4. Robust Evaluation
- Fmax computation across multiple thresholds (0.01 to 0.95)
- AUPRC (Area Under Precision-Recall Curve)
- Per-ontology and combined metrics

## Output Structure

```
output/
├── checkpoints/
│   ├── best.pt           # Best model by validation loss
│   ├── latest.pt         # Most recent checkpoint
│   ├── history.json      # Training history
│   └── test_results.json # Final test metrics
├── graphs/               # Preprocessed protein graphs
│   ├── graphs_batch_*.pt
│   └── graph_index.json
└── logs/
    ├── train_v2.txt
    └── evaluate_v2.txt
```

## Usage

### Basic Training
```bash
python train_v2.py --graphs-dir output/graphs
```

### With Custom Settings
```bash
python train_v2.py \
    --graphs-dir output/graphs \
    --annotation-file annotations/nrPDB-GO_2019.06.18_annot.tsv \
    --checkpoint-dir output/checkpoints \
    --batch-size 4 \
    --epochs 100 \
    --lr 0.001 \
    --grad-accum 8
```

### Resume Training
```bash
python train_v2.py \
    --graphs-dir output/graphs \
    --resume output/checkpoints/latest.pt \
    --epochs 150
```

### Enable Advanced Features
```bash
# Use Asymmetric Loss (from model_improved.py)
python train_v2.py --graphs-dir output/graphs --use-asl

# Enable Mixed Precision Training
python train_v2.py --graphs-dir output/graphs --use-amp

# Use class weights for imbalance
python train_v2.py --graphs-dir output/graphs --use-class-weights
```

## Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--graphs-dir` | `output/graphs` | Directory with preprocessed graphs |
| `--annotation-file` | `annotations/...` | GO annotation TSV file |
| `--checkpoint-dir` | `output/checkpoints` | Checkpoint directory |
| `--batch-size` | 4 | Batch size |
| `--hidden-channels` | 128 | Hidden layer dimension |
| `--epochs` | 100 | Number of training epochs |
| `--lr` | 0.001 | Learning rate |
| `--grad-accum` | 8 | Gradient accumulation steps |
| `--use-stable-model` | True | Use StableProteinGNN (GINEConv) |
| `--use-improved` | False | Use improved model (GIN+GAT) |
| `--use-asl` | False | Use Asymmetric Loss |
| `--use-amp` | False | Enable mixed precision |
| `--use-class-weights` | False | Use class weights |
| `--no-edge-features` | False | Disable edge features |
| `--resume` | None | Resume from checkpoint |

## Strengths

1. **Stable and Proven** - Well-tested baseline with reproducible results
2. **Memory Efficient** - Works on 8GB GPU with gradient accumulation
3. **Edge-Aware** - Incorporates spatial information via distance features
4. **Balanced Performance** - Reasonable Fmax across all three ontologies
5. **Production Ready** - Includes checkpointing, logging, error handling

## Limitations

1. **Class Imbalance** - Standard BCE doesn't handle rare classes optimally
2. **Equal Loss Weighting** - BP (1941 classes) can dominate the loss
3. **Random Bias Initialization** - Starts without prior knowledge of class frequencies
4. **Conservative Thresholds** - May not be optimal for each ontology

## When to Use v2

- **Baseline establishment** - Get stable reference performance
- **Quick training** - Need faster iterations (fewer hyperparameters)
- **Limited resources** - Works reliably on standard hardware
- **Production deployment** - Proven stability and error handling
- **Comparison studies** - Standard baseline for benchmarking

## Related Files

- **Model:** [model_stable.py](model_stable.py) - StableProteinGNN architecture
- **Dataset:** [dataset.py](dataset.py) - Data loading and preprocessing
- **Config:** [config.py](config.py) - Configuration parameters
- **Annotations:** [go_annotations.py](go_annotations.py) - GO term parsing
- **Evaluation:** Metrics in [train_v2.py](train_v2.py) lines 59-132

## Citation

If using this baseline in your work:
```
Baseline protein function prediction using GINEConv with edge features,
trained on chain-level PDB graphs with GO term annotations.
Architecture: 3-layer GINEConv, 128 hidden dimensions, ~321K parameters.
```

## Changelog

### Version 2.0 (Current)
- Stable GINEConv architecture with edge features
- Gradient accumulation for memory efficiency
- Separate prediction heads for MF/BP/CC
- Robust error handling and checkpointing
- Fmax and AUPRC evaluation metrics

### Previous Versions
- **v1:** Initial implementation (deprecated)
- Used basic GCN layers without edge features
- Less stable memory handling
