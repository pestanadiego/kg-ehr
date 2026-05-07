import json
import os

import numpy as np
import torch
import wandb

from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.models import RNN, Transformer
from pyhealth.tasks import drug_recommendation_mimic3_fn, mortality_prediction_mimic3_fn, readmission_prediction_mimic3_fn
from pyhealth.trainer import Trainer

from train import sample_wise_auprc 


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _wandb_init(cfg, baseline_name: str):
    wandb.init(
        project=cfg.logging.project,
        entity=cfg.logging.entity,
        name=f"baseline-{baseline_name}" if cfg.logging.run_name is None else cfg.logging.run_name,
        mode=cfg.logging.mode,
        config={"baseline": baseline_name, "task": cfg.task.name, "seed": cfg.seed},
        tags=["baseline", baseline_name],
        reinit=True,
    )


def _save_results(cfg, task_name: str, metrics: dict) -> None:
    path = os.path.join(cfg.paths.results_dir, f"baseline_{task_name}.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[baseline] wrote {path}")


def _build_dataset(cfg, task_fn):
    ds = MIMIC3Dataset(
        root=cfg.pyhealth.mimic_root,
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        code_mapping={"NDC": ("ATC", {"target_kwargs": {"level": 3}})},
        dev=cfg.pyhealth.dev_mode,
        refresh_cache=cfg.pyhealth.refresh_cache,
    )
    return ds.set_task(task_fn)


# ---------------------------------------------------------------------------
# Task 1: Drug Recommendation (Transformer)
# ---------------------------------------------------------------------------

def run_drug_rec_baseline(cfg) -> dict:
    _wandb_init(cfg, "drug_rec_transformer")
    sample_ds = _build_dataset(cfg, drug_recommendation_mimic3_fn)
    train_ds, val_ds, test_ds = split_by_patient(sample_ds, [0.8, 0.1, 0.1])
    bs = cfg.baseline.drug_rec.batch_size
    train_loader = get_dataloader(train_ds, batch_size=bs, shuffle=True)
    val_loader = get_dataloader(val_ds, batch_size=bs, shuffle=False)
    test_loader = get_dataloader(test_ds, batch_size=bs, shuffle=False)

    model = Transformer(
        dataset=sample_ds,
        feature_keys=["conditions", "procedures", "drugs_hist"],
        label_key="drugs",
        mode="multilabel",
    )
    trainer = Trainer(model=model)
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=cfg.baseline.drug_rec.epochs,
        optimizer_params={"lr": cfg.baseline.drug_rec.lr},
        monitor="pr_auc_samples",  # PyHealth's per-sample AUPRC
    )
    metrics = trainer.evaluate(test_loader)

    # manual sample-wise AUPRC + Precision@k / Recall@k
    y_true, y_score = _collect_predictions(trainer, model, test_loader)
    metrics["auprc_sample_manual"] = sample_wise_auprc(y_true, y_score)
    metrics["precision_at_10"], metrics["recall_at_10"] = _precision_recall_at_k(y_true, y_score, 10)
    metrics["precision_at_20"], metrics["recall_at_20"] = _precision_recall_at_k(y_true, y_score, 20)

    print("[baseline drug_rec] test:", metrics)
    wandb.log({f"test/{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    _save_results(cfg, "drug_rec", metrics)
    wandb.finish()
    return metrics


# ---------------------------------------------------------------------------
# Task 2: In-Hospital Mortality (RNN)
# ---------------------------------------------------------------------------

def run_mortality_baseline(cfg) -> dict:
    _wandb_init(cfg, "mortality_rnn")
    sample_ds = _build_dataset(cfg, mortality_prediction_mimic3_fn)
    train_ds, val_ds, test_ds = split_by_patient(sample_ds, [0.8, 0.1, 0.1])
    bs = cfg.baseline.mortality.batch_size
    train_loader = get_dataloader(train_ds, batch_size=bs, shuffle=True)
    val_loader = get_dataloader(val_ds, batch_size=bs, shuffle=False)
    test_loader = get_dataloader(test_ds, batch_size=bs, shuffle=False)

    model = RNN(
        dataset=sample_ds,
        feature_keys=["conditions", "procedures"],
        label_key="label",
        mode="binary",
    )
    trainer = Trainer(model=model)
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=cfg.baseline.mortality.epochs,
        optimizer_params={"lr": cfg.baseline.mortality.lr},
        monitor="pr_auc",
    )
    metrics = trainer.evaluate(test_loader)
    print("[baseline mortality] test:", metrics)
    wandb.log({f"test/{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    _save_results(cfg, "mortality", metrics)
    wandb.finish()
    return metrics


# ---------------------------------------------------------------------------
# Task 3: Readmission (RNN)
# ---------------------------------------------------------------------------

def run_readmission_baseline(cfg) -> dict:
    _wandb_init(cfg, "readmission_rnn")
    sample_ds = _build_dataset(cfg, readmission_prediction_mimic3_fn)
    train_ds, val_ds, test_ds = split_by_patient(sample_ds, [0.8, 0.1, 0.1])
    bs = cfg.baseline.readmission.batch_size
    train_loader = get_dataloader(train_ds, batch_size=bs, shuffle=True)
    val_loader = get_dataloader(val_ds, batch_size=bs, shuffle=False)
    test_loader = get_dataloader(test_ds, batch_size=bs, shuffle=False)

    model = RNN(
        dataset=sample_ds,
        feature_keys=["conditions", "procedures"],
        label_key="label",
        mode="binary",
    )
    trainer = Trainer(model=model)
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=cfg.baseline.readmission.epochs,
        optimizer_params={"lr": cfg.baseline.readmission.lr},
        monitor="pr_auc",
    )
    metrics = trainer.evaluate(test_loader)
    print("[baseline readmission] test:", metrics)
    wandb.log({f"test/{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    _save_results(cfg, "readmission", metrics)
    wandb.finish()
    return metrics


# ---------------------------------------------------------------------------
# Helpers for drug-rec extra metrics
# ---------------------------------------------------------------------------

def _collect_predictions(trainer, model, loader):
    model.eval()
    device = next(model.parameters()).device
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(**batch)
            ys.append(out["y_true"].cpu().numpy())
            ps.append(out["y_prob"].cpu().numpy())
    return np.concatenate(ys, axis=0), np.concatenate(ps, axis=0)


def _precision_recall_at_k(y_true, y_score, k: int) -> tuple[float, float]:
    if y_true.ndim == 1:
        return float("nan"), float("nan")
    topk = np.argsort(-y_score, axis=1)[:, :k]
    rows = np.arange(y_true.shape[0])[:, None]
    hits = y_true[rows, topk]
    n_pos = y_true.sum(axis=1)
    precision = hits.sum(axis=1) / k
    recall = np.where(n_pos > 0, hits.sum(axis=1) / np.maximum(n_pos, 1), np.nan)
    return float(np.nanmean(precision)), float(np.nanmean(recall))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def run_baseline(cfg) -> dict:
    name = cfg.task.name
    if name == "drug_rec":
        return run_drug_rec_baseline(cfg)
    if name == "mortality":
        return run_mortality_baseline(cfg)
    if name == "readmission":
        return run_readmission_baseline(cfg)
    raise SystemExit(f"unknown task.name: {name}")
