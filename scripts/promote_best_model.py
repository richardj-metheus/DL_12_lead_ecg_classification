"""
Promotes the best model across all our experiments based on validation AUC. THese models get run on test (Should actually retrain on test and validation sets for best results but nah)

    python scripts/promote_best_model.py
    python scripts/promote_best_model.py --experiment ecg-model-comparison-integrated
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
from mlflow.tracking import MlflowClient


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Promote best run per model to champion")
    p.add_argument(
        "--experiment", default="ecg-model-comparison-integrated",
        help="MLflow experiment name to search",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print the selection table without writing to the registry",
    )
    return p.parse_args()


def find_best_runs(client: MlflowClient, experiment_name: str) -> dict[str, object]:
    """
    Return a dict of {model_name: run} where each run is the one with the
    highest best_val_auroc for that model within the experiment.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.best_val_auroc > 0",
        order_by=["metrics.best_val_auroc DESC"],
        max_results=1000,
    )

    if not runs:
        raise ValueError("No completed runs with best_val_auroc found.")

    best: dict[str, object] = {}
    for run in runs:
        name = run.data.params.get("model_name")
        if name is None:
            continue
        if name not in best:
            best[name] = run

    return best


def promote(
    client:      MlflowClient,
    best_runs:   dict[str, object],
    dry_run:     bool,
) -> list[dict]:

    results = []

    for model_name, run in sorted(best_runs.items()):
        run_id   = run.info.run_id
        val_auroc = run.data.metrics.get("best_val_auroc", float("nan"))

        # Find the registered model version produced by this run
        version_num = None
        try:
            versions = client.search_model_versions(f"name='{model_name}'")
            for v in versions:
                if v.run_id == run_id:
                    version_num = v.version
                    break
        except Exception:
            pass   # model may not be in registry yet (training skipped log_model)

        status = "skipped (not in registry)"
        if version_num is not None:
            if not dry_run:
                client.set_registered_model_alias(
                    name=model_name,
                    alias="champion",
                    version=version_num,
                )
            status = f"v{version_num} → champion" + (" [dry-run]" if dry_run else "")

        results.append({
            "model":       model_name,
            "run_id":      run_id,
            "val_auroc":   val_auroc,
            "version":     version_num,
            "status":      status,
        })

    return results


def print_table(results: list[dict]) -> None:
    results_sorted = sorted(results, key=lambda r: r["val_auroc"], reverse=True)
    print("\n" + "=" * 80)
    print(f"{'Model':<35}  {'Val AUROC':>9}  {'Registry status'}")
    print("-" * 80)
    for r in results_sorted:
        auroc_str = f"{r['val_auroc']:.4f}" if r["val_auroc"] == r["val_auroc"] else "  n/a "
        print(f"{r['model']:<35}  {auroc_str:>9}  {r['status']}")
    print("=" * 80)
    print("\nRun IDs (pass to evaluate_all.py --run-ids if needed):")
    for r in results_sorted:
        print(f"  {r['model']:<35} {r['run_id']}")
    print()


def main() -> None:
    args = parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    client = MlflowClient()

    print(f"Searching experiment: {args.experiment}")
    best_runs = find_best_runs(client, args.experiment)
    print(f"Found {len(best_runs)} model(s) with completed runs.")

    results = promote(client, best_runs, dry_run=args.dry_run)
    print_table(results)


if __name__ == "__main__":
    main()
