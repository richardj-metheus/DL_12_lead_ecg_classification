"""
Train all models sequentially under a single MLflow experiment.

Runs every model one after the other in a single Python process so that:
  - MLflow's SQLite backend is never hit by concurrent writers
  - The full 12 GB of GPU VRAM is available to each model in turn
  - Python imports, data loading, and the MLflow connection are paid once

Usage:
    python scripts/train_all.py
    python scripts/train_all.py --experiment "ecg-model-comparison-integrated"
    python scripts/train_all.py --skip xresnet1d101_eca_crosslead lstm
    python scripts/train_all.py --only baseline_resnet lstm
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
import traceback
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train import train_one_run  # noqa: E402

# Model roster
# Each entry: (registry_key, config_path)
# Order matters - heavier models are placed after lighter ones so an early
# failure on a small model doesn't block a long xresnet run.
MODELS = [
    ("baseline_resnet",           "configs/resnet_train.yaml"),
    ("resnet_attention",          "configs/resnet_attention_train.yaml"),
    ("lstm",                      "configs/lstm_train.yaml"),
    ("lstm_attention",            "configs/lstm_attention_train.yaml"),
    ("xresnet1d101",              "configs/xresnet_train.yaml"),
    ("xresnet1d101_eca",          "configs/xresnet_eca_train.yaml"),
    ("xresnet1d101_eca_crosslead","configs/xresnet_eca_crosslead_train.yaml"),
    ("xresnet1d101_attnpool",     "configs/xresnet_attnpool_train.yaml"),
    ("xresnet1d101_eca_attnpool", "configs/xresnet_eca_attnpool_train.yaml"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train all models sequentially")
    p.add_argument(
        "--experiment", default="ecg-model-comparison-integrated",
        help="MLflow experiment name for all runs",
    )
    p.add_argument(
        "--data-dir", default="data/processed",
        help="Path to processed data relative to project root",
    )
    p.add_argument(
        "--skip", nargs="*", default=[],
        metavar="MODEL",
        help="Model names to skip (e.g. --skip xresnet1d101_eca_crosslead lstm)",
    )
    p.add_argument(
        "--only", nargs="*", default=[],
        metavar="MODEL",
        help="Run only these models — overrides --skip",
    )
    return p.parse_args()


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s" if h else f"{m:02d}m {s:02d}s"


def main() -> None:
    args = parse_args()

    # ── Build the roster for this run ─────────────────────────────────────────
    roster = MODELS
    if args.only:
        roster = [(m, c) for m, c in MODELS if m in args.only]
    elif args.skip:
        roster = [(m, c) for m, c in MODELS if m not in args.skip]

    if not roster:
        print("No models selected. Check --only / --skip arguments.")
        sys.exit(1)

    print("=" * 60)
    print(f"Training {len(roster)} model(s)")
    print(f"Experiment : {args.experiment}")
    print(f"Data dir   : {args.data_dir}")
    print(f"Models     : {', '.join(m for m, _ in roster)}")
    print("=" * 60)

    results  = []
    failures = []
    wall_start = time.time()

    for i, (model_name, config_path) in enumerate(roster, start=1):
        print(f"\n[{i}/{len(roster)}] {model_name}")
        print(f"  config : {config_path}")
        print("-" * 60)

        cfg_path = PROJECT_ROOT / config_path
        if not cfg_path.exists():
            msg = f"Config not found: {cfg_path}"
            print(f"  SKIP — {msg}")
            failures.append({"model": model_name, "error": msg})
            continue

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        t0 = time.time()
        try:
            result = train_one_run(
                cfg=cfg,
                model_name=model_name,
                run_name=model_name,
                data_dir=args.data_dir,
                experiment=args.experiment,
            )
            elapsed = time.time() - t0
            results.append({
                "model":          model_name,
                "run_id":         result["run_id"],
                "best_val_auroc": result["best_val_auroc"],
                "elapsed":        elapsed,
            })
            print(f"  ✓  AUROC {result['best_val_auroc']:.4f}  |  {_fmt_time(elapsed)}")

        except Exception:
            elapsed = time.time() - t0
            tb = traceback.format_exc()
            print(f"  ✗  FAILED after {_fmt_time(elapsed)}")
            print(tb)
            failures.append({"model": model_name, "error": tb})

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = time.time() - wall_start
    print("\n" + "=" * 60)
    print(f"Done — {_fmt_time(total_elapsed)} wall time")
    print("=" * 60)

    if results:
        print(f"\n{'Model':<35}  {'AUROC':>7}  {'Time':>10}  Run ID")
        print("-" * 75)
        for r in sorted(results, key=lambda x: x["best_val_auroc"], reverse=True):
            print(
                f"{r['model']:<35}  {r['best_val_auroc']:>7.4f}"
                f"  {_fmt_time(r['elapsed']):>10}  {r['run_id'][:8]}"
            )

    if failures:
        print(f"\n{len(failures)} model(s) failed:")
        for f in failures:
            print(f"  ✗  {f['model']}")

    print(f"\nMLflow UI: mlflow ui --backend-store-uri sqlite:///{PROJECT_ROOT}/mlflow.db")


if __name__ == "__main__":
    main()
