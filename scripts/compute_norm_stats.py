"""
Compute global normalization
CLI code:
    python scripts/compute_norm_stats.py
    python scripts/compute_norm_stats.py --data-dir data/processed
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import FOLD_MAP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute training-set normalisation stats")
    p.add_argument("--data-dir", default="data/processed")
    return p.parse_args()

def main() -> None:
    args     = parse_args()
    data_dir = PROJECT_ROOT / args.data_dir
    out_path = data_dir / "train_norm_stats.npz"
    print("Loading metadata...")
    meta = pl.read_parquet(data_dir / "metadata.parquet")
    meta = meta.with_row_index("row_idx")
    meta = meta.filter(pl.col("strat_fold").is_in(FOLD_MAP["train"]))
    train_indices = meta["row_idx"].to_numpy()
    print(f"  Training samples (folds 1-8): {len(train_indices):,}")

    print("Memory-mapping signals...")
    signals = np.load(data_dir / "signals_100hz.npz", mmap_mode="r")["signals"]

    CHUNK = 500
    n_leads= signals.shape[1]
    total_sum= np.zeros(n_leads, dtype=np.float64)
    total_sq = np.zeros(n_leads, dtype=np.float64)
    total_count = 0  

    n_chunks = (len(train_indices)+ CHUNK -1)//CHUNK
    print(f"Computing statistics in {n_chunks} chunks of {CHUNK}...")

    for chunk_num, start in enumerate(range(0, len(train_indices), CHUNK), 1):
        idx   = train_indices[start : start + CHUNK]
        chunk = signals[idx].astype(np.float64)  # (<=CHUNK, 12, 1000)
        total_sum += chunk.sum(axis=(0, 2))
        total_sq  += (chunk ** 2).sum(axis=(0, 2))
        total_count += chunk.shape[0] * chunk.shape[2]

        if chunk_num % 5 == 0 or chunk_num == n_chunks:
            pct = 100 * chunk_num / n_chunks
            print(f"  {chunk_num}/{n_chunks}  ({pct:.0f}%)", end="\r")

    print()

    mean = total_sum/total_count
    var  = total_sq/total_count- mean**2
    var  = np.maximum(var, 0.0)
    std  = np.sqrt(var)
    std  = np.where(std < 1e-8, 1.0, std) 

    print("\nPer-lead statistics:")
    lead_names = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
    print(f"  {'Lead':<6}  {'Mean':>10}  {'Std':>10}")
    print(f"  {'-'*30}")
    for i, name in enumerate(lead_names):
        print(f"  {name:<6}  {mean[i]:>10.4f}  {std[i]:>10.4f}")

    np.savez(out_path, mean=mean.astype(np.float32), std=std.astype(np.float32))
    print(f"\nSaved → {out_path}")
    print("Run training as normal — PTBXLDataset will load these stats automatically.")


if __name__ == "__main__":
    main()
