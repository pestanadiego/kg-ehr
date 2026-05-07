# KG-EHR

KG-EHR trains a knowledge-graph augmented EHR model on MIMIC-III tasks through PyHealth.

- Code-only medical KG from ICD-9, ATC, hierarchy, and co-occurrence edges.
- Anchor seeding from patient input codes directly into KG nodes.
- BFS/PPR subgraph construction, graph propagation, and residual fusion with the EHR encoder.

## Repository

```text
main.py        entry point for KG build, baselines, training, and evaluation
kg.py          KG construction and R-GCN index pretraining
model.py       KG-EHR modules
train.py       dataset setup, training loop, evaluation, metrics
baselines.py   PyHealth baseline runners
config.yaml    default publication configuration
```

Generated data, checkpoints, indexes, wandb runs, MIMIC-III files, and optional UMLS artifacts are intentionally ignored by git.

## Setup

```bash
pip install -r requirements.txt
```

Update `config.yaml` before running:

- `pyhealth.mimic_root`: local MIMIC-III directory.
- `task.name`: one of `drug_rec`, `mortality`, or `readmission`.
- `logging.mode`: keep `disabled` for local reproducibility, or set to `online`/`offline` for wandb.

The default configuration uses the code-only KG:

```yaml
kg.use_umls: false
```

## Run

Build the task-specific KG and frozen index:

```bash
python main.py --mode build_kg
```

Train KG-EHR:

```bash
python main.py --mode train_method
```

Run a PyHealth baseline:

```bash
python main.py --mode baseline
```

Evaluate a saved checkpoint:

```bash
python main.py --mode eval --ckpt out/ckpt/best_<task>.pt
```
