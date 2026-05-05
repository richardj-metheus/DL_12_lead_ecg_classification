"""
Implement all the data processing in Strodthoff

Wraps signals_100hz.npz + metadata.parquet and splits by the official
PTB-XL strat_fold assignments 1-8 train, 9 val, 10 test
Contains the get_item function I use to get row by row datapoints. Note that I used to normalize by lead which completely removed all the
amplitude features from the dataset. This is why there is a script to normalize over the dataset.
"""
from pathlib import Path

import logging
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
FOLD_MAP: dict[str, list[int]] = {
    "train": list(range(1, 9)),  # folds 1-8
    "val":   [9],
    "test":  [10],
}

class PTBXLDataset(Dataset):
    """
    Args:
    --data_dir: Path to data/processed/signals_100hz.npz and metadata.parquet.
    """

    def __init__(self, data_dir: str | Path, split: str = "train") -> None:
        assert split in FOLD_MAP, f"split must be one of {list(FOLD_MAP)}"
        data_dir = Path(data_dir)

        meta = pl.read_parquet(data_dir/"metadata.parquet")
        meta = meta.with_row_index("row_idx")
        meta = meta.filter(pl.col("strat_fold").is_in(FOLD_MAP[split])) # Strodthoff splits

        self.indices = meta["row_idx"].to_numpy()
        label_cols  = [f"label_{sc}" for sc in SUPERCLASSES]
        self.labels = meta.select(label_cols).to_numpy().astype(np.float32)

        self.signals = np.load(
            data_dir/"signals_100hz.npz", mmap_mode="r" #need map otherwise load massive 1gb into mem
        )["signals"]
        stats_path = data_dir / "train_norm_stats.npz"
        if stats_path.exists():
            stats           = np.load(stats_path)
            self._norm_mean = stats["mean"]# (12,) float32
            self._norm_std  = stats["std"]# (12,) float32
        else:
            self._norm_mean = None
            self._norm_std  = None
            log.warning(
                "train_norm_stats.npz not found in %s. "
                "Falling back to per-sample z-score. "
                "Run scripts/compute_norm_stats.py to generate dataset-level stats.",
                data_dir,
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        sig = self.signals[self.indices[i]].copy() 
        # need to copy because memory map is read only

        if self._norm_mean is not None:
            # Dataset-level z-score: fixed training-set mean/std per lead.
            sig = (sig - self._norm_mean[:, None]) / self._norm_std[:, None]
        else:
            # Per-sample fallback
            mean = sig.mean(axis=-1, keepdims=True)
            std  = sig.std(axis=-1, keepdims=True)
            std  = np.where(std < 1e-8, 1.0, std)
            sig  = (sig - mean) / std

        return (
            torch.from_numpy(sig),
            torch.from_numpy(self.labels[i]),
        )

    @property
    def pos_weight(self) -> torch.Tensor:
        """
        NB for imbalanced set! Per-class positive weight for BCEWithLogitsLoss:
        
        pos_weight[c] = (# negatives for class c) / (# positives for class c)
        """
        pos = self.labels.sum(axis=0)
        neg = len(self.labels) - pos
        return torch.tensor(neg / np.clip(pos, 1, None), dtype=torch.float32)
