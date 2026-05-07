import json
import math
import os
import time
import numpy as np
import torch
import wandb
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from pyhealth.datasets import MIMIC3Dataset, split_by_patient
from pyhealth.tasks import drug_recommendation_mimic3_fn, mortality_prediction_mimic3_fn, readmission_prediction_mimic3_fn

import model as kg_model
from path_utils import resolve_variant_paths


class _SimpleLabelTokenizer:
    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab

    def convert_tokens_to_indices(self, tokens: list[str]) -> list[int]:
        return [self.vocab[t] for t in tokens if t in self.vocab]

    def get_vocabulary_size(self) -> int:
        return len(self.vocab)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def sample_wise_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.ndim == 1:
        return float(average_precision_score(y_true, y_score))
    aps = []
    for i in range(y_true.shape[0]):
        if y_true[i].sum() == 0:
            continue
        aps.append(average_precision_score(y_true[i], y_score[i]))
    if not aps:
        return float("nan")
    return float(np.mean(aps))


def precision_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> tuple[float, float]:
    if y_true.ndim != 2:
        return float("nan"), float("nan")
    topk = np.argsort(-y_score, axis=1)[:, :k]
    rows = np.arange(y_true.shape[0])[:, None]
    hits = y_true[rows, topk]
    n_pos = y_true.sum(axis=1)
    precision = hits.sum(axis=1) / k
    recall = np.where(n_pos > 0, hits.sum(axis=1) / np.maximum(n_pos, 1), np.nan)
    return float(np.nanmean(precision)), float(np.nanmean(recall))


def task_metrics(task_name: str, y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    if task_name == "drug_rec":
        m = {"auprc_sample": sample_wise_auprc(y_true, y_score)}
        m["precision_at_10"], m["recall_at_10"] = precision_recall_at_k(y_true, y_score, 10)
        m["precision_at_20"], m["recall_at_20"] = precision_recall_at_k(y_true, y_score, 20)
        return m
    # binary tasks
    y_true = y_true.reshape(-1)
    y_score = y_score.reshape(-1)
    return {
        "auroc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, y_score)),
    }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_TASK_FNS = {
    "drug_rec": drug_recommendation_mimic3_fn,
    "mortality": mortality_prediction_mimic3_fn,
    "readmission": readmission_prediction_mimic3_fn,
}


def _build_pyhealth(cfg):
    ds = MIMIC3Dataset(
        root=cfg.pyhealth.mimic_root,
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        code_mapping={"NDC": ("ATC", {"target_kwargs": {"level": 3}})},
        dev=cfg.pyhealth.dev_mode,
        refresh_cache=cfg.pyhealth.refresh_cache,
    )
    sample_ds = ds.set_task(_TASK_FNS[cfg.task.name])
    return sample_ds, split_by_patient(sample_ds, [0.8, 0.1, 0.1])


def _build_tokenizer_from_kg(kg_state: dict, pyhealth_sample_ds, cfg) -> kg_model._Tokenizer:
    vocab = dict(kg_state["vocab"])

    alias: dict[str, int] = {}
    alias_to_node: dict[str, int] = {}
    for k, v in vocab.items():
        prefix, code = k.split("_", 1)
        if code not in alias:
            alias[code] = v  # first prefix wins; that's fine here
            alias_to_node[code] = v

    if 0 in alias.values():
        alias = {k: v + 1 for k, v in alias.items()}
        vocab = {k: v + 1 for k, v in vocab.items()}
        kg_state["vocab"] = vocab  # keep in sync
    max_len = getattr(cfg.model, "max_token_len", None)
    tokenizer = kg_model._Tokenizer(alias, pad_id=0, max_token_len=max_len)
    width = max(alias.values(), default=0) + 1
    token_to_node = torch.full((width,), -1, dtype=torch.long)
    for code, token_id in alias.items():
        token_to_node[token_id] = int(alias_to_node[code])
    tokenizer.token_to_node = token_to_node
    return tokenizer


def _drug_label_dim(sample_ds) -> int:
    if hasattr(sample_ds, "get_label_tokenizer"):
        tok = sample_ds.get_label_tokenizer()
        return tok.get_vocabulary_size()

    seen = set()
    for s in sample_ds:
        for d in s.get("drugs", []):
            seen.add(d)
    return len(seen)


def _collate(samples: list[dict]) -> dict[str, list]:
    out: dict[str, list] = {}
    for s in samples:
        for k, v in s.items():
            out.setdefault(k, []).append(v)
    return out


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------

def _scheduler(optimizer, total_steps: int, warmup_pct: float):
    warmup = max(1, int(warmup_pct * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _wandb_init(cfg, run_name_suffix: str = ""):
    name = cfg.logging.run_name or f"method-{cfg.task.name}{run_name_suffix}"
    wandb.init(
        project=cfg.logging.project,
        entity=cfg.logging.entity,
        name=name,
        mode=cfg.logging.mode,
        config={
            "task": cfg.task.name,
            "seed": cfg.seed,
            "model": vars(cfg.model),
            "kg": vars(cfg.kg),
            "ablation": vars(cfg.ablation) if hasattr(cfg, "ablation") else {},
        },
        tags=["method", cfg.task.name],
        reinit=True,
    )


def artifact_suffix(cfg) -> str:
    parts: list[str] = []
    ablation = getattr(cfg, "ablation", None)
    if bool(getattr(ablation, "no_kg", False)):
        parts.append("noKG")
    if bool(getattr(ablation, "no_ppr_pruning", False)):
        parts.append("noPPR")
    if int(getattr(cfg.model, "r_hop", 1)) == 0:
        parts.append("r0")
    if getattr(cfg.kg, "use_umls", False):
        parts.append("umls")
    return "".join(f"-{p}" for p in parts)


def _build_tokenizer_from_data(train_ds, cfg) -> kg_model._Tokenizer:
    seen: set[str] = set()
    for s in train_ds:
        for visits in (s.get("conditions", []), s.get("procedures", []), s.get("drugs_hist", [])):
            for visit in visits:
                if isinstance(visit, str):
                    seen.add(visit)
                else:
                    seen.update(visit)
    alias = {code: i + 1 for i, code in enumerate(sorted(seen))}
    max_len = getattr(cfg.model, "max_token_len", None)
    tokenizer = kg_model._Tokenizer(alias, pad_id=0, max_token_len=max_len)
    tokenizer.token_to_node = torch.full((len(alias) + 1,), -1, dtype=torch.long)
    return tokenizer


def _build_model_and_adapter(cfg):
    resolve_variant_paths(cfg)
    no_kg = bool(getattr(getattr(cfg, "ablation", object()), "no_kg", False))
    kg_state = None if no_kg else torch.load(cfg.paths.index_file, map_location="cpu", weights_only=False)
    if kg_state is not None:
        expected_umls = bool(getattr(cfg.kg, "use_umls", False))
        actual_umls = bool(kg_state.get("use_umls", False))
        if actual_umls != expected_umls:
            raise RuntimeError(
                f"KG artifact {cfg.paths.index_file} has use_umls={actual_umls}, "
                f"but config has kg.use_umls={expected_umls}."
            )
        kg_task = kg_state.get("task_name")
        if kg_task != cfg.task.name:
            raise RuntimeError(
                f"KG artifact {cfg.paths.index_file} was built for task={kg_task!r}; "
                f"re-run `python main.py --mode build_kg` with task.name={cfg.task.name!r}."
            )
        if expected_umls:
            relation_types = list(kg_state.get("relation_types", []))
            if "maps_to" not in relation_types:
                raise RuntimeError(f"UMLS KG artifact {cfg.paths.index_file} has no maps_to relation.")
            maps_to_id = relation_types.index("maps_to")
            if not bool((kg_state["edge_type"] == maps_to_id).any().item()):
                raise RuntimeError(
                    f"UMLS KG artifact {cfg.paths.index_file} has zero maps_to edges; "
                    "check UMLS mapping paths and source filters."
                )
    sample_ds, splits = _build_pyhealth(cfg)
    train_ds, val_ds, test_ds = splits

    # Vocab sizing
    tokenizer = _build_tokenizer_from_data(train_ds, cfg) if no_kg else _build_tokenizer_from_kg(kg_state, sample_ds, cfg)
    vocab_size = max(tokenizer.vocab.values()) + 2  # +1 for PAD, +1 for safety

    if cfg.task.name == "drug_rec":
        label_tok = sample_ds.get_label_tokenizer() if hasattr(sample_ds, "get_label_tokenizer") else None
        if label_tok is None:
            drug_codes: set[str] = set()
            for s in sample_ds:
                for x in s.get("drugs", []):
                    if isinstance(x, str):
                        drug_codes.add(x)
                    else:
                        drug_codes.update(x)
            label_vocab = {c: i for i, c in enumerate(sorted(drug_codes))}
            label_tok = _SimpleLabelTokenizer(label_vocab)
        drug_dim = label_tok.get_vocabulary_size()
        tokenizer.label_tokenizer = label_tok
        tokenizer.label_size = drug_dim
    else:
        drug_dim = 1

    Z = None if kg_state is None else kg_state["Z"]
    edge_index = None if kg_state is None else kg_state["edge_index"]
    edge_type = None if kg_state is None else kg_state["edge_type"]
    num_relations = 0 if kg_state is None else kg_state["num_relations"]
    model = kg_model.KGEHRModel(
        cfg=cfg,
        vocab_size=vocab_size,
        drug_vocab_size=drug_dim,
        Z=Z,
        edge_index=edge_index,
        edge_type=edge_type,
        num_relations=num_relations,
        token_to_node=getattr(tokenizer, "token_to_node", None),
    )

    adapter = kg_model.make_adapter(cfg.task.name)
    return model, adapter, tokenizer, splits, drug_dim


_AMP_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _autocast_ctx(cfg, device):
    name = getattr(cfg.train, "amp_dtype", "float32")
    dtype = _AMP_DTYPES.get(name, torch.float32)
    enabled = device.type == "cuda" and dtype != torch.float32
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=enabled)


def _epoch_step(model, adapter, tokenizer, loader, optimizer, scheduler, cfg, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()
    ys, ps = [], []
    total = 0.0
    n_steps = 0
    n_total = len(loader)
    accum = max(1, int(getattr(cfg.train, "grad_accum_steps", 1))) if train else 1
    if train:
        optimizer.zero_grad(set_to_none=True)
    for raw in loader:
        batch = adapter(raw, tokenizer)
        tokens = batch["tokens"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.set_grad_enabled(train), _autocast_ctx(cfg, device):
            out = model(tokens, mask)
            logits = out["logits"]
            loss_task = kg_model.task_loss(logits, labels, cfg.task.name)
            loss = loss_task
            extra: dict[str, float] = {"loss_task": float(loss_task.item())}
        if train:
            (loss / accum).backward()
            is_step_boundary = ((n_steps + 1) % accum == 0) or ((n_steps + 1) == n_total)
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (n_steps % cfg.logging.log_every_n_steps) == 0:
                wandb.log({"train/loss_total": float(loss.item()), **{f"train/{k}": v for k, v in extra.items()}})
        # Collect predictions for metrics
        if cfg.task.name == "drug_rec":
            probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
            ys.append(labels.detach().cpu().numpy())
        else:
            probs = torch.sigmoid(logits.float().view(-1)).detach().cpu().numpy()
            ys.append(labels.view(-1).detach().cpu().numpy())
        ps.append(probs)
        total += float(loss.item())
        n_steps += 1
    y_true = np.concatenate(ys, axis=0) if ys else np.array([])
    y_score = np.concatenate(ps, axis=0) if ps else np.array([])
    return total / max(1, n_steps), y_true, y_score


def _monitor_metric(task_name: str, metrics: dict[str, float]) -> float:
    if task_name == "drug_rec":
        return metrics.get("auprc_sample", float("nan"))
    if task_name == "mortality":
        return metrics.get("auroc", float("nan"))
    return metrics.get("auprc", float("nan"))


def train_method(cfg) -> None:
    suffix = artifact_suffix(cfg)
    _wandb_init(cfg, suffix)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, adapter, tokenizer, splits, _ = _build_model_and_adapter(cfg)
    model = model.to(device)
    if cfg.logging.watch_model:
        wandb.watch(model, log="all", log_freq=200)
    train_ds, val_ds, test_ds = splits

    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=_collate, num_workers=cfg.train.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=_collate, num_workers=cfg.train.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=_collate, num_workers=cfg.train.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    accum = max(1, int(getattr(cfg.train, "grad_accum_steps", 1)))
    optim_steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_steps = cfg.train.epochs * optim_steps_per_epoch
    scheduler = _scheduler(optimizer, total_steps, cfg.train.warmup_pct)

    best_val = -float("inf")
    best_path = os.path.join(cfg.paths.ckpt_dir, f"best_{cfg.task.name}{suffix}.pt")
    patience = cfg.train.patience
    bad_epochs = 0

    for epoch in range(cfg.train.epochs):
        train_loss, _, _ = _epoch_step(model, adapter, tokenizer, train_loader, optimizer, scheduler, cfg, device, train=True)
        val_loss, val_y, val_p = _epoch_step(model, adapter, tokenizer, val_loader, optimizer, scheduler, cfg, device, train=False)
        val_metrics = task_metrics(cfg.task.name, val_y, val_p)
        wandb.log({"epoch": epoch, "train/epoch_loss": train_loss, "val/epoch_loss": val_loss, **{f"val/{k}": v for k, v in val_metrics.items()}})
        score = _monitor_metric(cfg.task.name, val_metrics)
        print(f"[ep {epoch+1}/{cfg.train.epochs}] train={train_loss:.4f} val={val_loss:.4f} monitor={score:.4f}")
        if score > best_val:
            best_val = score
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg) if not hasattr(cfg, "__dict__") else cfg, "epoch": epoch}, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[early-stop] no val improvement for {patience} epochs; stopping at epoch {epoch+1}")
                break

    # test with best checkpoint
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state["state_dict"])
    _, test_y, test_p = _epoch_step(model, adapter, tokenizer, test_loader, optimizer, scheduler, cfg, device, train=False)
    test_metrics = task_metrics(cfg.task.name, test_y, test_p)
    print(f"[test] {test_metrics}")
    if not bool(getattr(getattr(cfg, "ablation", object()), "no_kg", False)):
        empty = getattr(model, "anchor_empty_patients", 0)
        total_seen = getattr(model, "anchor_total_patients", 0)
        print(f"[anchors] empty-anchor patients observed: {empty}/{total_seen}")
    wandb.log({f"test/{k}": v for k, v in test_metrics.items()})

    out_path = os.path.join(cfg.paths.results_dir, f"method_{cfg.task.name}{suffix}.json")
    with open(out_path, "w") as f:
        json.dump({
            "test": test_metrics,
            "best_val": best_val,
            "ckpt": best_path,
            "seed": cfg.seed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wandb_run_id": wandb.run.id if wandb.run is not None else None,
            "wandb_run_name": wandb.run.name if wandb.run is not None else None,
        }, f, indent=2, default=str)
    print(f"[results] wrote {out_path}")
    wandb.finish()


def evaluate(cfg, ckpt_path: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, adapter, tokenizer, splits, _ = _build_model_and_adapter(cfg)
    model = model.to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["state_dict"])
    _, _, test_ds = splits
    test_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=_collate, num_workers=cfg.train.num_workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)  # unused
    scheduler = _scheduler(optimizer, 1, 0.0)
    _, y, p = _epoch_step(model, adapter, tokenizer, test_loader, optimizer, scheduler, cfg, device, train=False)
    metrics = task_metrics(cfg.task.name, y, p)
    print(f"[eval] {ckpt_path} -> {metrics}")
    run_tag = f"-s{cfg.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_path = os.path.join(cfg.paths.results_dir, f"eval_{cfg.task.name}{run_tag}.json")
    with open(out_path, "w") as f:
        json.dump({
            "metrics": metrics,
            "ckpt": ckpt_path,
            "seed": cfg.seed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, default=str)
