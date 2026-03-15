# Protein Function Prediction Pipeline - Usage Guide

## Quick Start

### Run Everything (Complete Pipeline)

```bash
python run_pipeline.py --step all
```

This executes all 4 steps in order:

1. Create PDB subset (representative proteins)
2. Convert PDBs to graphs
3. Train the model
4. Evaluate and generate predictions

---

## Individual Steps

### Check Your Setup

Check CUDA availability and dependencies:

```bash
python run_pipeline.py --step check
```

### Step 1: Create PDB Subset

Select representative proteins based on GO term coverage:

```bash
python run_pipeline.py --step subset
```

**With custom size:**

```bash
python run_pipeline.py --step subset --subset-size 0.5  # 0.5 GB instead of 1 GB
```

**Output:** `output/pdbs_subset/`

---

### Step 2: Convert PDB to Graphs

Transform PDB structures into PyTorch Geometric graph objects:

```bash
python run_pipeline.py --step graphs
```

**Output:** `output/graphs/graphs_batch_*.pt`

---

### Step 3: Train Model

Train the StableProteinGNN model:

```bash
python run_pipeline.py --step train
```

**With custom settings:**

```bash
# Adjust batch size and epochs
python run_pipeline.py --step train --batch-size 4 --epochs 100

# Use lightweight model
python run_pipeline.py --step train --lite

# Specify hidden channels
python run_pipeline.py --step train --batch-size 8 --epochs 50
```

**Resume training from checkpoint:**

```bash
python run_pipeline.py --step train --resume output/checkpoints/latest.pt
```

**Continue training for more epochs:**

```bash
python run_pipeline.py --step train --resume output/checkpoints/latest.pt --epochs 150
```

**Output:** `output/checkpoints/best.pt`, `output/checkpoints/latest.pt`

---

### Step 4: Evaluate Model

Test the model and generate predictions:

```bash
python run_pipeline.py --step evaluate
```

**Outputs:**

- `output/evaluation_results.json` - Detailed metrics (Fmax, AUPRC, precision/recall)
- `output/predictions.json` - All predictions for 161 test proteins
- `output/evaluation_report.txt` - Human-readable summary

---

## Advanced Usage

### Custom Directories

```bash
# Use different PDB source
python run_pipeline.py --step all --pdb-dir /path/to/pdbs

# Specify output location
python run_pipeline.py --step train --output-dir my_output

# Use pre-generated graphs
python run_pipeline.py --step train --graphs-dir path/to/graphs
```

### Custom Annotation File

```bash
python run_pipeline.py --step all --annotation-file annotations/custom_annot.tsv
```

---

## Pipeline Steps Overview

| Step         | What It Does                                          | Output                       | Skip If Exists                   |
| ------------ | ----------------------------------------------------- | ---------------------------- | -------------------------------- |
| **subset**   | Selects representative PDBs based on GO term coverage | `output/pdbs_subset/`        | `subset_manifest.json` exists    |
| **graphs**   | Converts PDB structures to PyG graph objects          | `output/graphs/`             | `graphs_batch_*.pt` files exist  |
| **train**    | Trains the StableProteinGNN model                     | `output/checkpoints/best.pt` | `best.pt` exists                 |
| **evaluate** | Tests model, generates metrics & predictions          | `output/evaluation_*.json`   | `evaluation_results.json` exists |

---

## Smart Pipeline Behavior

The pipeline **automatically skips completed steps** when using `--step all`:

```bash
# First run - executes all 4 steps
python run_pipeline.py --step all

# Second run - skips everything (all outputs exist)
python run_pipeline.py --step all
```

---

## Force Re-running Steps

To force re-execution, delete the relevant output:

```bash
# Force re-training
rm output/checkpoints/best.pt
python run_pipeline.py --step train

# Force re-evaluation
rm output/evaluation_results.json
python run_pipeline.py --step evaluate

# Force complete restart
rm -rf output/
python run_pipeline.py --step all
```

---

## Typical Workflows

### First Time Setup (From Scratch)

```bash
# 1. Check your environment
python run_pipeline.py --step check

# 2. Run everything
python run_pipeline.py --step all
```

### After Making Model Changes

```bash
# 1. Delete old checkpoint
rm output/checkpoints/best.pt

# 2. Re-train with new model
python run_pipeline.py --step train --epochs 100

# 3. Re-evaluate
python run_pipeline.py --step evaluate
```

### Continue Existing Training

```bash
# Train for 50 more epochs from latest checkpoint
python run_pipeline.py --step train --resume output/checkpoints/latest.pt --epochs 150
```

### Re-evaluate Without Re-training

```bash
# Delete evaluation results
rm output/evaluation_results.json output/predictions.json output/evaluation_report.txt

# Re-run evaluation
python run_pipeline.py --step evaluate
```

### Experiment with Different Hyperparameters

```bash
# Backup current checkpoint
cp output/checkpoints/best.pt output/checkpoints/best_backup.pt

# Train with different settings
rm output/checkpoints/best.pt
python run_pipeline.py --step train --batch-size 8 --epochs 100

# If results are worse, restore backup
mv output/checkpoints/best_backup.pt output/checkpoints/best.pt
```

---

## Command Line Arguments Reference

### General Arguments

- `--step` - Pipeline step to run: `all`, `check`, `subset`, `graphs`, `train`, `evaluate`
- `--pdb-dir` - Directory containing PDB files (default: `pdbs`)
- `--annotation-file` - GO annotation TSV file (default: `annotations/nrPDB-GO_2019.06.18_annot.tsv`)
- `--output-dir` - Base output directory (default: `output`)

### Subset Arguments

- `--subset-size` - Target subset size in GB (default: `1.0`)

### Training Arguments

- `--graphs-dir` - Directory with preprocessed graphs (default: `output/graphs`)
- `--batch-size` - Training batch size (default: `8`)
- `--epochs` - Number of training epochs (default: `100`)
- `--lite` - Use lightweight model variant
- `--resume` - Resume training from checkpoint file

---

## Example Commands

```bash
# Complete pipeline with custom settings
python run_pipeline.py --step all --subset-size 2.0 --batch-size 4 --epochs 50

# Train only, large batch size
python run_pipeline.py --step train --batch-size 16 --epochs 200

# Evaluate with custom output location
python run_pipeline.py --step evaluate --output-dir results

# Check environment only
python run_pipeline.py --step check
```

---

## Current Project Status

Based on your workspace:

- ✅ **Graphs created:** `output/graphs/` (28 batch files, 1,604 proteins)
- ✅ **Model trained:** `output/checkpoints/best.pt` (47 epochs, val_loss=0.056)
- ✅ **Evaluation done:** `output/evaluation_results.json` generated

### Current Performance Metrics

- **MF Fmax:** 0.36 (threshold: 0.11)
- **BP Fmax:** 0.27 (threshold: 0.16)
- **CC Fmax:** 0.36 (threshold: 0.11)
- **Combined Fmax:** 0.30 (threshold: 0.16)

---

## Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size
python run_pipeline.py --step train --batch-size 2
```

### Missing Dependencies

```bash
# Check what's missing
python run_pipeline.py --step check

# Install missing packages
pip install -r requirements.txt
```

### Training Too Slow

```bash
# Use fewer epochs or smaller subset
python run_pipeline.py --step train --epochs 50
python run_pipeline.py --step subset --subset-size 0.5
```

---

## Output Files Explained

### Training Outputs

- `output/checkpoints/best.pt` - Best model (lowest validation loss)
- `output/checkpoints/latest.pt` - Most recent model (for resuming)
- `output/graphs/progress.json` - Training history (loss, metrics per epoch)

### Evaluation Outputs

- `output/evaluation_results.json` - Complete metrics at multiple thresholds
- `output/predictions.json` - All 161 test proteins with probabilities and labels
- `output/evaluation_report.txt` - Human-readable summary table

### Graph Outputs

- `output/graphs/graphs_batch_XXXX.pt` - Batched protein graphs
- `output/graphs/graph_index.json` - Mapping of protein IDs to batch files

---

## Enhanced Training (v3) - Improved Accuracy

The `train_v3.py` script implements several improvements for better accuracy:

### Key Improvements

1. **Ontology-Aware Loss Weighting** - Prevents BP (1941 classes) from dominating
   - MF loss weight: 1.0
   - CC loss weight: 0.7
   - BP loss weight: 0.5

2. **Asymmetric Loss (ASL)** - Better for class imbalance
   - gamma_pos = 0 (no extra focus on hard positives)
   - gamma_neg = 2 (down-weight easy negatives)
   - clip = 0.05 (probability margin)

3. **Class-Prior Bias Initialization** - Improves early calibration
   - Initializes output biases using: `bias = log(p / (1-p))`
   - Where `p` is the class frequency in training data

### Run Enhanced Training

```bash
# Basic usage (outputs to output_v3/)
python train_v3.py --graphs-dir output/graphs

# With all options
python train_v3.py \
    --graphs-dir output/graphs \
    --annotation-file annotations/nrPDB-GO_2019.06.18_annot.tsv \
    --output-dir output_v3 \
    --batch-size 4 \
    --epochs 100 \
    --lr 0.001 \
    --grad-accum 8

# Adjust ASL settings (if needed)
python train_v3.py --graphs-dir output/graphs --asl-gamma-neg 3.0

# Disable bias initialization (for comparison)
python train_v3.py --graphs-dir output/graphs --no-bias-init
```

### Output Structure

All v3 outputs are stored in `output_v3/` to avoid overwriting baseline results:

```
output_v3/
├── checkpoints/
│   ├── best_loss.pt      # Best by validation loss
│   ├── best_fmax.pt      # Best by combined Fmax
│   ├── latest.pt         # Most recent checkpoint
│   ├── history.json      # Training history
│   └── test_results.json # Final test metrics
└── evaluation_report.txt  # Human-readable summary
```

### Expected Improvements

The enhanced training should improve:

- **BP Fmax** - Most affected by loss weighting and ASL
- **Combined Fmax** - Better balance across ontologies
- **Calibration** - More accurate probability predictions

### Command Line Arguments (v3)

| Argument            | Default           | Description                         |
| ------------------- | ----------------- | ----------------------------------- |
| `--graphs-dir`      | `output/graphs`   | Directory with preprocessed graphs  |
| `--annotation-file` | `annotations/...` | GO annotation TSV file              |
| `--output-dir`      | `output_v3`       | Output directory (separate from v2) |
| `--batch-size`      | `4`               | Batch size                          |
| `--epochs`          | `100`             | Number of training epochs           |
| `--lr`              | `0.001`           | Learning rate                       |
| `--grad-accum`      | `8`               | Gradient accumulation steps         |
| `--asl-gamma-pos`   | `0.0`             | ASL gamma for positives             |
| `--asl-gamma-neg`   | `2.0`             | ASL gamma for negatives             |
| `--asl-clip`        | `0.05`            | ASL probability clip                |
| `--no-bias-init`    | -                 | Disable class-prior bias init       |
| `--use-amp`         | -                 | Enable mixed precision              |
| `--resume`          | -                 | Resume from checkpoint              |

---

## Next Steps to Improve Performance

1. **Use Enhanced Training (v3):** Run `python train_v3.py --graphs-dir output/graphs`
2. **Train longer:** Current 47 epochs → Try 100-200 epochs
3. **Adjust thresholds:** Use optimal thresholds (0.11-0.16) instead of 0.5
4. **Tune hyperparameters:** Try different learning rates, model depths
5. **Add more data:** If you have additional PDB files

---

## Need Help?

Check the main docstring in `run_pipeline.py`:

```bash
python run_pipeline.py --help
```
