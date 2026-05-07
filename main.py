import argparse
import os
from types import SimpleNamespace

import yaml

from path_utils import resolve_variant_paths
from pyhealth.utils import set_seed


def _to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_ns(x) for x in d]
    return d


def load_config(path: str) -> SimpleNamespace:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _to_ns(raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--mode",
        default=None,
        choices=["build_kg", "baseline", "train_method", "eval"],
        help="overrides config.mode if provided",
    )
    ap.add_argument("--ckpt", default=None, help="checkpoint path for eval mode")
    args = ap.parse_args()

    cfg = load_config(args.config)
    resolve_variant_paths(cfg)
    mode = args.mode or cfg.mode
    os.makedirs(cfg.paths.out_dir, exist_ok=True)
    os.makedirs(cfg.paths.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.paths.results_dir, exist_ok=True)

    if mode in ("build_kg",):
        os.environ["WANDB_MODE"] = "disabled"

    set_seed(cfg.seed)

    if mode == "build_kg":
        from kg import build_and_pretrain_index

        build_and_pretrain_index(cfg)
    elif mode == "baseline":
        from baselines import run_baseline

        run_baseline(cfg)
    elif mode == "train_method":
        from train import train_method

        train_method(cfg)
    elif mode == "eval":
        if args.ckpt is None:
            raise SystemExit("--ckpt is required for eval mode")
        from train import evaluate

        evaluate(cfg, args.ckpt)
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
