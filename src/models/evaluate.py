"""
Loads a model logged by train.py, evaluates it on test split,
and logs all metrics + plots back to the same MLflow run.

python -m src.models.evaluate 
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

# Allow running as `python src/models/evaluate.py` from the project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from src.data.dataset import PTBXLDataset, SUPERCLASSES

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.WARNING,
)
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.5


def compute_metrics(
    y_true:    np.ndarray,
    y_score:   np.ndarray,
    threshold: float = THRESHOLD,
) -> dict[str, float]:
    """
    Compute all evaluation metrics from predictions and ground truth.
    Returns a flat dict ready to pass to mlflow.log_metrics().
    """
    y_pred = (y_score >= threshold).astype(int)
    metrics = {}

    per_class_auroc = roc_auc_score(y_true, y_score, average=None)
    metrics["test_auroc_macro"] = float(per_class_auroc.mean())
    for sc, auc in zip(SUPERCLASSES, per_class_auroc):
        metrics[f"test_auroc_{sc}"] = float(auc) # this is the most important metric

    metrics["test_f1_macro"]   = float(f1_score(y_true, y_pred, average="macro",   zero_division=0))
    metrics["test_f1_micro"]   = float(f1_score(y_true, y_pred, average="micro",   zero_division=0))
    metrics["test_f1_samples"] = float(f1_score(y_true, y_pred, average="samples", zero_division=0))

    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for sc, f1 in zip(SUPERCLASSES, per_class_f1):
        metrics[f"test_f1_{sc}"] = float(f1)

    metrics["test_exact_match_accuracy"] = float(accuracy_score(y_true, y_pred))

    for i, sc in enumerate(SUPERCLASSES):
        metrics[f"test_label_acc_{sc}"] = float(
            (y_pred[:, i] == y_true[:, i]).mean()
        )

    return metrics


def plot_confusion_matrices(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    save_path: Path,
) -> Path:
    """1×5 grid of confusion matrices, one per superclass."""
    fig, axes = plt.subplots(1, len(SUPERCLASSES), figsize=(18, 4))

    for ax, sc, i in zip(axes, SUPERCLASSES, range(len(SUPERCLASSES))):
        cm       = confusion_matrix(y_true[:, i], y_pred[:, i])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct   = cm / np.where(row_sums == 0, 1, row_sums) * 100

        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(2):
            for c in range(2):
                ax.text(
                    c, r,
                    f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)",
                    ha="center", va="center", fontsize=9,
                    color="white" if cm_pct[r, c] > 50 else "black",
                )
        ax.set_title(sc, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Neg", "Pos"])

    plt.suptitle("Per-Class Confusion Matrices", fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_positive_rates(
    y_true:    np.ndarray,
    y_score:   np.ndarray,
    save_path: Path,
) -> Path:
    """Bar chart comparing true label prevalence vs mean predicted probability."""
    mean_true = y_true.mean(axis=0)
    mean_prob = y_score.mean(axis=0)
    x     = np.arange(len(SUPERCLASSES))
    width = 0.35

    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, mean_true, width=width, label="True positive rate")
    plt.bar(x + width / 2, mean_prob, width=width, label="Predicted positive rate")
    plt.xticks(x, SUPERCLASSES)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Rate")
    plt.title("Label prevalence vs predicted positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


@torch.no_grad()
def run_inference(
    model:  torch.nn.Module,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (y_score, y_true) — both shape (N, 5)."""
    model.eval()
    all_probs, all_labels = [], []

    for signals, labels in loader:
        signals = signals.to(DEVICE)
        logits  = model(signals)
        probs   = torch.sigmoid(logits).cpu()
        all_probs.append(probs.numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_probs), np.concatenate(all_labels)

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a logged MLflow model on a held-out split")
    p.add_argument("--run-id",     required=True, help="MLflow run ID that produced the model")
    p.add_argument("--data-dir",   default="data/processed")
    p.add_argument("--split",      default="test", choices=["val", "test"])
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args()


def main() -> None:
    args         = parse_args()
    project_root = Path(__file__).resolve().parents[2]

    mlflow.set_tracking_uri(f"sqlite:///{project_root / 'mlflow.db'}")

    log.info("Loading model from run %s", args.run_id)
    model = mlflow.pytorch.load_model(f"runs:/{args.run_id}/model")
    model = model.to(DEVICE)

    data_dir = project_root / args.data_dir
    eval_ds  = PTBXLDataset(data_dir, split=args.split)
    log.info("Evaluating on %s split: %d samples", args.split, len(eval_ds))

    eval_loader = DataLoader(
        eval_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=0, pin_memory=True,
    )

    log.info("Running inference...")
    y_score, y_true = run_inference(model, eval_loader)

    log.info("Computing metrics...")
    metrics = compute_metrics(y_true, y_score)

    print(f"\n{'─'*50}")
    print(f"Evaluation — split: {args.split}  |  run: {args.run_id[:8]}...")
    print(f"{'─'*50}")
    print(f"  Macro AUROC       : {metrics['test_auroc_macro']:.4f}")
    print(f"  Macro F1          : {metrics['test_f1_macro']:.4f}")
    print(f"  Exact-match acc   : {metrics['test_exact_match_accuracy']:.4f}")
    print(f"\n  Per-class AUROC:")
    for sc in SUPERCLASSES:
        print(f"    {sc:5s}: {metrics[f'test_auroc_{sc}']:.4f}")
    print(f"\n  Per-class F1:")
    for sc in SUPERCLASSES:
        print(f"    {sc:5s}: {metrics[f'test_f1_{sc}']:.4f}")
    print(f"{'─'*50}\n")

    y_pred = (y_score >= THRESHOLD).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path  = Path(tmp)
        cm_path   = plot_confusion_matrices(y_true, y_pred,  tmp_path / "confusion_matrices.png")
        rate_path = plot_positive_rates(y_true, y_score,     tmp_path / "positive_rates.png")

        with mlflow.start_run(run_id=args.run_id):
            mlflow.log_metrics(metrics)
            mlflow.set_tag("evaluated_on", args.split)
            mlflow.log_artifact(str(cm_path),   artifact_path="evaluation")
            mlflow.log_artifact(str(rate_path), artifact_path="evaluation")

    log.info("Done. Results logged to run %s", args.run_id)


if __name__ == "__main__":
    main()
