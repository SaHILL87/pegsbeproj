# V6 Quick Start Guide

## Prerequisites

1. Graphs from v2 pipeline must exist:

   ```
   output/graphs/
   ├── graphs_batch_0000.pt
   ├── graphs_batch_0001.pt
   └── ...
   ```

2. GO annotations file:
   ```
   annotations/nrPDB-GO_2019.06.18_annot.tsv
   ```

## Running V6 Training

### Option 1: Complete Pipeline (Recommended)

```bash
python run_pipeline_v6.py --all --epochs 100 --embed-dim 64
```

This runs the entire workflow and generates a comparison report.

### Option 2: Direct Training

```bash
python train_v6.py \
    --graphs-dir output/graphs \
    --checkpoint-dir output_v6/checkpoints \
    --epochs 100 \
    --embed-dim 64 \
    --embed-dropout 0.1
```

### Option 3: Ablation Study

```bash
python run_pipeline_v6.py --ablation --epochs 50
```

Tests embedding dimensions: 32, 64, 128

## Training Parameters

| Parameter         | Default | Description                                  |
| ----------------- | ------- | -------------------------------------------- |
| `--epochs`        | 100     | Maximum training epochs                      |
| `--batch-size`    | 4       | Batch size (effective: 32 with accumulation) |
| `--embed-dim`     | 64      | Embedding dimension (32/64/128)              |
| `--embed-dropout` | 0.1     | Dropout applied to embeddings                |
| `--embed-l2`      | 0.0     | Explicit L2 regularization on embeddings     |

## Expected Timeline

- **Training time**: ~2-4 hours (100 epochs, RTX 4060)
- **Memory usage**: ~3-5 GB GPU RAM
- **Disk space**: ~500 MB for checkpoints

## Monitoring Training

Training progress is logged to:

- Terminal output (real-time)
- `output_v6/logs/train_v6_TIMESTAMP.txt`
- `output_v6/checkpoints/history.json`

Key metrics to watch:

- **Val Loss**: Should decrease steadily
- **MF Fmax**: Primary metric (target: >0.36)
- **Embedding L2**: Should stabilize, not explode
- **Avg Similarity**: Should stay <0.7 (avoid collapse)

## After Training

### 1. Compare with v2

```bash
python train_v6.py --compare
```

Generates: `output_v6/v6_comparison_report.json`

### 2. Analyze Embeddings

```python
import torch

data = torch.load('output_v6/checkpoints/learned_embeddings.pt')
embeddings = data['embeddings']  # [20, 64]
analysis = data['analysis']

print(analysis)
```

### 3. Generate Report

```bash
python run_pipeline_v6.py --report
```

Creates: `output_v6/V6_EXPERIMENT_REPORT.md`

## Troubleshooting

### Out of Memory

- Reduce `--batch-size` to 2
- Check GPU memory: `nvidia-smi`
- Clear cache: restart Python

### Slow Training

- Enable GPU: Check `torch.cuda.is_available()`
- Reduce `--epochs` for testing
- Use smaller embedding: `--embed-dim 32`

### Poor Performance

- Check if graphs exist and are valid
- Verify annotations file is correct
- Compare learning curves in history.json

## Expected Results

Based on v2 baseline (MF Fmax ~0.36):

- **Best case**: +2-5% improvement
- **Realistic**: ±1% (similar to v2)
- **Acceptable**: Within 2% of v2

If v6 matches or improves v2, it demonstrates that:

- Learnable embeddings can capture useful representations
- No pretrained models needed for this task
- Model is learning from structure + GO labels

## Next Steps After v6

1. **If v6 ≈ v2**: Learnable embeddings work but don't add much
2. **If v6 > v2**: Consider using v6 for deployment (no ESM dependency)
3. **If v6 < v2**: Stick with one-hot encoding (v2)

Compare all versions:

```bash
python -c "
import json
for v in ['v2', 'v5', 'v6']:
    path = f'output_{v}/checkpoints/test_results.json' if v != 'v2' else 'output/checkpoints/test_results.json'
    try:
        with open(path) as f:
            data = json.load(f)
            mf = data['mf']['fmax']
            print(f'{v}: MF Fmax = {mf:.4f}')
    except:
        print(f'{v}: No results')
"
```
