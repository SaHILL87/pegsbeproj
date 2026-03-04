# v12 HPUGO Pipeline — Walkthrough

## What Was Built

Three new files complete the HPUGO training pipeline:

| File | Purpose | Lines |
|------|---------|-------|
| [dataset.py](file:///c:/Users/PREXAM/Documents/BEProj/dataset.py) | PyG dataset with batch-file indexing + data splits | ~200 |
| [go_dag.py](file:///c:/Users/PREXAM/Documents/BEProj/go_dag.py) | GO OBO parser → DAG hierarchy edges + label frequencies | ~190 |
| [run_pipeline_v12.py](file:///c:/Users/PREXAM/Documents/BEProj/run_pipeline_v12.py) | Full 4-step pipeline orchestrator | ~620 |

Pre-existing: [go_annotations.py](file:///c:/Users/PREXAM/Documents/BEProj/go_annotations.py) (user-provided)

## Architecture

```mermaid
graph TD
    A["PDB files"] -->|pdb_to_pyg_v10| B["v10 Graphs (.pt batches)"]
    B -->|pdb_to_pyg_v11| C["ESM2 Embeddings"]
    B --> D["dataset.py: ProteinGODataset"]
    C --> D
    E["go_annotations.py: Parser"] --> D
    F["go-basic.obo"] -->|go_dag.py| G["DAG Hierarchy Edges"]
    D --> H["run_pipeline_v12.py"]
    G --> H
    H -->|"model_v12.py"| I["ProteinGNNv12 + HPUGOLoss"]
    I --> J["Fmax + AUPR (MF/BP/CC)"]
```

## Verification

| Test | Result |
|------|--------|
| `go_dag.py go-basic.obo` | 38,739 terms (MF=10,123, BP=24,547, CC=4,069) |
| `dataset.py` self-test | Imports clean |
| `run_pipeline_v12.py --help` | All 20+ CLI args displayed |

## How to Run

```bash
# Full pipeline (graph gen + ESM2 + training + eval):
python run_pipeline_v12.py --pdb-dir pdbs --output-dir output_v12

# Skip graph gen + ESM2 (if already done):
python run_pipeline_v12.py --skip-graph-gen --skip-esm2 \
    --graphs-dir <path> --output-dir output_v12

# Ablation study (disable PU + hierarchy):
python run_pipeline_v12.py --no-pu --no-hierarchy --output-dir output_v12_ablation

# Test-only (load best checkpoint):
python run_pipeline_v12.py --test-only --output-dir output_v12
```
