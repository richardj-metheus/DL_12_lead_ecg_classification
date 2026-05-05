"""
NOT IN USE
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import yaml
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.ptbxl import LABEL_COLUMNS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess PTB-XL ECG signals")
    p.add_argument("--raw-dir",       default="data/raw",       help="Input raw data directory")
    p.add_argument("--out-dir",       default="data/processed", help="Output directory for processed data")
    p.add_argument("--sampling-rate", type=int, default=100)
    p.add_argument("--config",        default="configs/features.yaml")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def locate_collected_artifacts(raw_dir: Path, out_dir: Path, sampling_rate: int) -> tuple[Path, Path]:
    signal_path = None
    metadata_path = None
    for base_dir in [out_dir, raw_dir, raw_dir.parent / "processed"]:
        candidate_signal = base_dir / f"signals_{sampling_rate}hz.npz"
        candidate_metadata = base_dir / "metadata.parquet"
        if candidate_signal.exists() and candidate_metadata.exists():
            signal_path = candidate_signal
            metadata_path = candidate_metadata
            break

    if signal_path is None or metadata_path is None:
        raise FileNotFoundError(
            "Could not find collected ECG artifacts. Expected signals_<hz>.npz and "
            "metadata.parquet under data/processed or the provided directories. "
            "Run `python src/data/collect.py` first."
        )
    return signal_path, metadata_path


def prepare_signals(raw_signals: np.ndarray, *, num_leads: int, target_length: int) -> np.ndarray:
    if raw_signals.ndim != 3:
        raise ValueError(f"Expected signals with shape (N, C, T) or (N, T, C), got {raw_signals.shape}")

    signals = raw_signals

    if signals.shape[1] != num_leads and signals.shape[2] == num_leads:
        signals = np.transpose(signals, (0, 2, 1))

    if signals.shape[1] != num_leads:
        raise ValueError(f"Expected {num_leads} leads, got shape {signals.shape}")

    current_length = signals.shape[2]
    if current_length > target_length:
        signals = signals[:, :, :target_length]
    elif current_length < target_length:
        pad_width = target_length - current_length
        signals = np.pad(signals, ((0, 0), (0, 0), (0, pad_width)), mode="constant")

    return signals.astype(np.float32, copy=False)


def extract_labels(metadata: pl.DataFrame) -> np.ndarray:
    missing_columns = [col for col in LABEL_COLUMNS if col not in metadata.columns]
    if missing_columns:
        raise KeyError(f"Missing label columns in metadata: {missing_columns}")

    return metadata.select(list(LABEL_COLUMNS)).to_numpy().astype(np.float32, copy=False)


def build_splits(metadata: pl.DataFrame, labels: np.ndarray, split_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "strat_fold" in metadata.columns and metadata["strat_fold"].null_count() == 0:
        folds = metadata["strat_fold"].to_numpy()
        train_idx = np.flatnonzero(np.isin(folds, [1, 2, 3, 4, 5, 6, 7, 8]))
        val_idx = np.flatnonzero(folds == 9)
        test_idx = np.flatnonzero(folds == 10)
        return train_idx, val_idx, test_idx

    train_size = float(split_cfg.get("train", 0.7))
    val_size = float(split_cfg.get("val", 0.15))
    test_size = float(split_cfg.get("test", 0.15))
    random_seed = int(split_cfg.get("random_seed", 42))
    use_stratify = bool(split_cfg.get("stratify", True))

    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("Train/val/test split ratios must add up to 1.0")

    indices = np.arange(labels.shape[0])
    label_signatures = np.array(["".join(row.astype(int).astype(str)) for row in labels])
    stratify_labels = label_signatures if use_stratify else None

    try:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(val_size + test_size),
            random_state=random_seed,
            shuffle=True,
            stratify=stratify_labels,
        )

        temp_signatures = label_signatures[temp_idx] if use_stratify else None
        val_fraction = val_size / (val_size + test_size)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=(1.0 - val_fraction),
            random_state=random_seed,
            shuffle=True,
            stratify=temp_signatures,
        )
    except ValueError:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(val_size + test_size),
            random_state=random_seed,
            shuffle=True,
            stratify=None,
        )
        val_fraction = val_size / (val_size + test_size)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=(1.0 - val_fraction),
            random_state=random_seed,
            shuffle=True,
            stratify=None,
        )

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def normalize_signals(
    signals: np.ndarray,
    train_idx: np.ndarray,
    normalization_cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    normalization_method = normalization_cfg.get("method", "z-score")
    train_signals = signals[train_idx]

    if normalization_method == "z-score":
        center = train_signals.mean(axis=(0, 2), keepdims=True)
        scale = train_signals.std(axis=(0, 2), keepdims=True)
    elif normalization_method == "min-max":
        center = train_signals.min(axis=(0, 2), keepdims=True)
        scale = train_signals.max(axis=(0, 2), keepdims=True) - center
    elif normalization_method == "none":
        center = np.zeros((1, signals.shape[1], 1), dtype=np.float32)
        scale = np.ones((1, signals.shape[1], 1), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported normalization method: {normalization_method}")

    scale = np.where(scale < 1e-6, 1.0, scale)
    signals = ((signals - center) / scale).astype(np.float32, copy=False)

    if normalization_method == "min-max":
        signals = np.clip(signals, 0.0, 1.0)

    return signals, center, scale, normalization_method


def annotate_metadata_splits(
    metadata: pl.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> pl.DataFrame:
    split_names = np.full(len(metadata), "unused", dtype=object)
    split_names[train_idx] = "train"
    split_names[val_idx] = "val"
    split_names[test_idx] = "test"
    return metadata.with_columns(pl.Series("split", split_names))


def save_featurized_outputs(
    out_dir: Path,
    signals: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    metadata: pl.DataFrame,
) -> tuple[Path, Path, Path, Path]:
    features_path = out_dir / "features.npz"
    splits_path = out_dir / "splits.npz"
    stats_path = out_dir / "normalization_stats.npz"
    metadata_out_path = out_dir / "metadata_featurized.parquet"
    np.savez_compressed(features_path, signals=signals, labels=labels)
    np.savez(splits_path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    np.savez(stats_path, center=center.astype(np.float32), scale=scale.astype(np.float32))
    metadata.write_parquet(metadata_out_path, compression="zstd")
    return features_path, splits_path, stats_path, metadata_out_path


def log_featurize_run(
    *,
    sampling_rate: int,
    signals: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    normalization_method: str,
    splits_path: Path,
    metadata_out_path: Path,
) -> None:
    with mlflow.start_run(run_name="featurize"):
        mlflow.log_params({
            "sampling_rate": sampling_rate,
            "num_leads": signals.shape[1],
            "target_length": signals.shape[2],
            "normalization": normalization_method,
            "n_labels": labels.shape[1],
        })
        mlflow.log_metrics({
            "n_samples": int(signals.shape[0]),
            "n_train": int(train_idx.size),
            "n_val": int(val_idx.size),
            "n_test": int(test_idx.size),
        })
        mlflow.log_artifact(str(splits_path), artifact_path="features")
        mlflow.log_artifact(str(metadata_out_path), artifact_path="features")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    signal_path, metadata_path = locate_collected_artifacts(raw_dir, out_dir, args.sampling_rate)
    raw_signals = np.load(signal_path)["signals"]
    metadata = pl.read_parquet(metadata_path)

    signals = prepare_signals(
        raw_signals,
        num_leads=int(config.get("num_leads", 12)),
        target_length=int(config.get("target_length", raw_signals.shape[-1])),
    )
    labels = extract_labels(metadata)
    train_idx, val_idx, test_idx = build_splits(metadata, labels, config.get("splits", {}))
    signals, center, scale, normalization_method = normalize_signals(
        signals,
        train_idx,
        config.get("normalization", {}),
    )
    metadata = annotate_metadata_splits(metadata, train_idx, val_idx, test_idx)
    _, splits_path, _, metadata_out_path = save_featurized_outputs(
        out_dir,
        signals,
        labels,
        train_idx,
        val_idx,
        test_idx,
        center,
        scale,
        metadata,
    )
    log_featurize_run(
        sampling_rate=args.sampling_rate,
        signals=signals,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        normalization_method=normalization_method,
        splits_path=splits_path,
        metadata_out_path=metadata_out_path,
    )


if __name__ == "__main__":
    main()
