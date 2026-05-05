"""
Script to sweep the number of attention heads in xresnet1d101_attnpool for tuning hyperparams

python scripts/sweep_attnpool_heads.py
python scripts/sweep_attnpool_heads.py --config configs/xresnet_train.yaml
python scripts/sweep_attnpool_heads.py --heads 1 2 4 8 16
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

# Ensure the project root is on sys.path regardless of where the script is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train import train_one_run  # noqa: E402


DEFAULT_HEAD_COUNTS = [1, 2, 4, 8, 16]
MODEL_NAME          = "xresnet1d101_attnpool"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sweep num_heads for xresnet1d101_attnpool"
    )
    p.add_argument(
        "--config", default="configs/xresnet_train.yaml",
        help="Base training config (relative to project root)",
    )
    p.add_argument(
        "--heads", nargs="+", type=int, default=DEFAULT_HEAD_COUNTS,
        metavar="N",
        help="Head counts to sweep (default: 1 2 4 8 16)",
    )
    p.add_argument(
        "--experiment", default="attnpool-heads-sweep",
        help="MLflow experiment name for all sweep runs",
    )
    p.add_argument(
        "--data-dir", default="src/data/processed",
        help="Path to processed data (relative to project root)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    base_cfg = yaml.safe_load((PROJECT_ROOT / args.config).read_text())

    print(f"Starting sweep over num_heads={args.heads}")
    print(f"MLflow experiment : {args.experiment}")
    print(f"Base config       : {args.config}")
    print("-" * 50)

    results = []

    for num_heads in args.heads:
        print(f"\n>>> num_heads={num_heads}")

        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("model", {})["num_heads"]   = num_heads
        cfg.setdefault("model", {})["num_classes"]  = cfg["model"].get("num_classes", 5)
        cfg["model_name"] = MODEL_NAME

        result = train_one_run(
            cfg=cfg,
            model_name=MODEL_NAME,
            run_name=f"attnpool_heads_{num_heads}",
            data_dir=args.data_dir,
            experiment=args.experiment,
        )
        results.append({"num_heads": num_heads, **result})

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Sweep complete — results summary")
    print("=" * 50)
    print(f"{'num_heads':>10}  {'best_val_auroc':>16}  {'run_id'}")
    print("-" * 50)
    for r in sorted(results, key=lambda x: x["best_val_auroc"], reverse=True):
        print(f"{r['num_heads']:>10}  {r['best_val_auroc']:>16.4f}  {r['run_id']}")
    print("=" * 50)

    best = max(results, key=lambda x: x["best_val_auroc"])
    print(f"\nBest: num_heads={best['num_heads']}  AUROC={best['best_val_auroc']:.4f}")


if __name__ == "__main__":
    main()
