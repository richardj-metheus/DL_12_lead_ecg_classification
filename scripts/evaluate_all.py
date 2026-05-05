"""
Run final test-set evaluation for the best run of every model in an experiment.

Workflow:
  1. Finds the best run per model (same logic as promote_best_model.py).
  2. Loads each model from MLflow, runs inference on fold 10 (test split).
  3. Logs test metrics + plots back to the original training run in MLflow.
  4. Prints a ranked final table — these are the numbers that go in the paper.

IMPORTANT: Run this once, after all hyperparameter decisions are frozen.
Evaluating on the test set to make further tuning decisions invalidates the
test split as an unbiased estimate of generalisation.

Usage:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --experiment ecg-model-comparison-integrated
    python scripts/evaluate_all.py --skip xresnet1d101_eca_crosslead
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader

from src.data.dataset import PTBXLDataset, SUPERCLASSES
from src.models.evaluate import (
    run_inference,
    compute_metrics,
    plot_confusion_matrices,
    plot_positive_rates,
)
# Trigger model registration so MLflow can deserialise any architecture
import src.models.resnet           
import src.models.resnet_attention 
import src.models.lstm             
import src.models.lstm_attention   
import src.models.xresnet1d101     
import src.models.xresnet1d101_attn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test-set evaluation for all best runs")
    p.add_argument(
        "--experiment", default="ecg-model-comparison-integrated",
        help="MLflow experiment to search for best runs",
    )
    p.add_argument(
        "--data-dir", default="data/processed",
        help="Path to processed data relative to project root",
    )
    p.add_argument(
        "--batch-size", type=int, default=128,
    )
    p.add_argument(
        "--skip", nargs="*", default=[],
        metavar="MODEL",
        help="Model names to skip",
    )
    return p.parse_args()


def find_best_runs(client: MlflowClient, experiment_name: str) -> dict[str, object]:
    """Return {model_name: best_run} sorted by best_val_auroc DESC."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.best_val_auroc > 0",
        order_by=["metrics.best_val_auroc DESC"],
        max_results=1000,
    )

    best: dict[str, object] = {}
    for run in runs:
        name = run.data.params.get("model_name")
        if name and name not in best:
            best[name] = run
    return best


def evaluate_run(
    run_id:      str,
    model_name:  str,
    data_dir:    Path,
    batch_size:  int,
) -> dict:
    """Load model, run on test split, return metrics dict."""
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    model = model.to(DEVICE).eval()

    test_ds = PTBXLDataset(data_dir, split="test")
    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=0, pin_memory=True,
    )

    y_score, y_true = run_inference(model, test_loader)
    metrics = compute_metrics(y_true, y_score)
    return metrics, y_score, y_true


def log_results_to_run(
    run_id:    str,
    metrics:   dict,
    y_true:    np.ndarray,
    y_score:   np.ndarray,
) -> None:
    """Write test metrics and plots back into the original training run."""
    y_pred = (y_score >= 0.5).astype(int)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path  = Path(tmp)
        cm_path   = plot_confusion_matrices(y_true, y_pred,  tmp_path / "test_confusion_matrices.png")
        rate_path = plot_positive_rates(y_true, y_score,     tmp_path / "test_positive_rates.png")

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            mlflow.set_tag("evaluated_on", "test")
            mlflow.log_artifact(str(cm_path),   artifact_path="test_evaluation")
            mlflow.log_artifact(str(rate_path), artifact_path="test_evaluation")


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}m {s:02d}s"


def main() -> None:
    args = parse_args()
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    client = MlflowClient()

    data_dir = PROJECT_ROOT / args.data_dir

    print(f"Searching experiment: {args.experiment}")
    best_runs = find_best_runs(client, args.experiment)

    # Apply --skip
    if args.skip:
        best_runs = {k: v for k, v in best_runs.items() if k not in args.skip}

    if not best_runs:
        print("No runs found. Check --experiment name.")
        sys.exit(1)

    print(f"Evaluating {len(best_runs)} model(s) on test split (fold 10)...")
    print("=" * 70)

    results  = []
    failures = []

    for model_name, run in best_runs.items():
        run_id     = run.info.run_id
        val_auroc  = run.data.metrics.get("best_val_auroc", float("nan"))
        print(f"\n  {model_name}  (run {run_id[:8]}...  val AUROC {val_auroc:.4f})")

        t0 = time.time()
        try:
            metrics, y_score, y_true = evaluate_run(
                run_id, model_name, data_dir, args.batch_size
            )
            log_results_to_run(run_id, metrics, y_true, y_score)
            elapsed = time.time() - t0

            results.append({
                "model":       model_name,
                "run_id":      run_id,
                "val_auroc":   val_auroc,
                "test_auroc":  metrics["test_auroc_macro"],
                "test_f1":     metrics["test_f1_macro"],
                "per_class":   {sc: metrics[f"test_auroc_{sc}"] for sc in SUPERCLASSES},
                "elapsed":     elapsed,
            })
            print(f"  ✓  test AUROC {metrics['test_auroc_macro']:.4f}  |  F1 {metrics['test_f1_macro']:.4f}  |  {_fmt_time(elapsed)}")

        except Exception:
            elapsed = time.time() - t0
            tb = traceback.format_exc()
            print(f"  ✗  FAILED after {_fmt_time(elapsed)}")
            print(tb)
            failures.append({"model": model_name, "error": tb})

    #  Final table
    print("\n" + "=" * 90)
    print("FINAL TEST-SET RESULTS  (fold 10 — PTB-XL official test split)")
    print("=" * 90)

    if results:
        results_sorted = sorted(results, key=lambda r: r["test_auroc"], reverse=True)

        # Header
        header = f"{'Model':<35}  {'Val':>6}  {'Test':>6}  {'F1':>6}  " + \
                 "  ".join(f"{sc:>5}" for sc in SUPERCLASSES) + "  Run ID"
        print(header)
        print("-" * len(header))

        for r in results_sorted:
            per = "  ".join(f"{r['per_class'][sc]:.4f}" for sc in SUPERCLASSES)
            print(
                f"{r['model']:<35}  {r['val_auroc']:>6.4f}  {r['test_auroc']:>6.4f}"
                f"  {r['test_f1']:>6.4f}  {per}  {r['run_id'][:8]}"
            )

        print()
        best = results_sorted[0]
        print(f"  Best model : {best['model']}  —  test AUROC {best['test_auroc']:.4f}")

    if failures:
        print(f"\n  {len(failures)} model(s) failed evaluation:")
        for f in failures:
            print(f"    ✗  {f['model']}")

    print(f"\n  MLflow UI: mlflow ui --backend-store-uri sqlite:///{PROJECT_ROOT}/mlflow.db")
    print()


if __name__ == "__main__":
    main()
