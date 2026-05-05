from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.utils.ptbxl import LABEL_NAMES


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_featurized_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    features_path = data_dir / "features.npz"
    splits_path = data_dir / "splits.npz"

    if not features_path.exists() or not splits_path.exists():
        raise FileNotFoundError(
            "Expected featurized artifacts at data/processed/features.npz and "
            "data/processed/splits.npz. Run `python src/features/featurize.py` first."
        )

    features = np.load(features_path)
    splits = np.load(splits_path)
    split_indices = {
        split_name: splits[f"{split_name}_idx"].astype(np.int64)
        for split_name in ("train", "val", "test")
    }
    signals = features["signals"].astype(np.float32)
    labels = features["labels"].astype(np.float32)
    return signals, labels, split_indices


def run_model_on_dataloader(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for batch_signals, batch_targets in dataloader:
            batch_signals = batch_signals.to(device)
            batch_targets = batch_targets.to(device)

            logits = model(batch_signals)
            if criterion is not None:
                loss = criterion(logits, batch_targets)
                total_loss += loss.item() * batch_signals.size(0)
                sample_count += batch_signals.size(0)

            all_targets.append(batch_targets.cpu().numpy())
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

    average_loss = (total_loss / sample_count) if criterion is not None and sample_count else None
    return np.concatenate(all_targets, axis=0), np.concatenate(all_probs, axis=0), average_loss


def summarize_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    include_f1_macro: bool = False,
    include_exact_match_accuracy: bool = False,
) -> dict[str, float]:
    per_class_scores: dict[str, float] = {}
    for idx, label_name in enumerate(LABEL_NAMES):
        if np.unique(y_true[:, idx]).size < 2:
            per_class_scores[label_name] = float("nan")
        else:
            per_class_scores[label_name] = float(roc_auc_score(y_true[:, idx], y_prob[:, idx]))

    valid_scores = [score for score in per_class_scores.values() if not np.isnan(score)]
    metrics: dict[str, float] = {
        "auroc_macro": float(np.mean(valid_scores)) if valid_scores else float("nan"),
    }

    predictions = (y_prob >= 0.5).astype(np.int32)
    if include_f1_macro:
        metrics["f1_macro"] = float(f1_score(y_true, predictions, average="macro", zero_division=0))
    if include_exact_match_accuracy:
        metrics["exact_match_accuracy"] = float(np.mean(np.all(predictions == y_true, axis=1)))

    for label_name, score in per_class_scores.items():
        metrics[f"auroc_{label_name}"] = score
    return metrics
