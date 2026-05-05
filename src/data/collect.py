"""
Collect data from physionet or downloaded files.

Command:
python src/data/collect.py [--offset N] [--save-every N]
"""
import argparse
import ast
import logging
import urllib.request
from pathlib import Path
import mlflow
import numpy as np
import polars as pl
import wfdb

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"
META_FILES = ["ptbxl_database.csv", "scp_statements.csv"]
LEADS = 12
SAMPLES = 1000 # 10s * 100 Hz

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.WARNING,  # Too many errors in the process
)
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

def download_metadata(ptbxl_root: Path) -> None:
    """Download ptbxl_database.csv and scp_statements.csv if not already downloaded - again please just download this unless you have 6 business days"""
    if (ptbxl_root / "ptbxl_database.csv").exists():
        log.info("Metadata already present — skipping download.")
        return
    log.info("Downloading PTB-XL metadata ...")
    ptbxl_root.mkdir(parents=True, exist_ok=True)
    for fname in META_FILES:
        dest = ptbxl_root / fname
        if not dest.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{fname}", dest)
            log.info("  %s", fname)
    log.info("Metadata download complete.")


def build_metadata(ptbxl_root: Path) -> pl.DataFrame:
    """Load CSVs, derive multi-hot superclass labels, return clean DataFrame."""
    meta_raw = pl.read_csv(ptbxl_root / "ptbxl_database.csv")
    scp_stmt = pl.read_csv(ptbxl_root / "scp_statements.csv").rename({"": "scp_code"})

    # SCP code → superclass lookup (diagnostic codes only, Strodthoff et al.)
    scp_to_super: dict[str, str] = {
        k: v["diagnostic_class"]
        for k, v in (
            scp_stmt
            .filter(pl.col("diagnostic") == 1.0)
            .select(["scp_code", "diagnostic_class"])
            .filter(pl.col("diagnostic_class").is_in(SUPERCLASSES))
            .rows_by_key("scp_code", unique=True, named=True)
        ).items()
    }
    log.info("SCP codes mapped: %d", len(scp_to_super))

    def parse_superclasses(scp_str: str) -> dict[str, int]:
        codes = ast.literal_eval(scp_str)
        active = {scp_to_super[c] for c in codes if c in scp_to_super}
        return {sc: int(sc in active) for sc in SUPERCLASSES}

    labels_df = pl.DataFrame(
        [parse_superclasses(s) for s in meta_raw["scp_codes"].to_list()]
    ).rename({sc: f"label_{sc}" for sc in SUPERCLASSES})

    keep_cols = [
        "ecg_id", "patient_id", "age", "sex",
        "filename_lr", "filename_hr", "strat_fold", "scp_codes",
    ]
    metadata = pl.concat([meta_raw.select(keep_cols), labels_df], how="horizontal")
    log.info("Metadata: %d records, %d columns", *metadata.shape)
    return metadata


def load_signals(
    metadata: pl.DataFrame,
    ptbxl_root: Path,
    offset: int,
    save_every: int,
    signals_path: Path,
) -> tuple[np.ndarray, list[int]]:
    """Stream 100 Hz signals from local cache or PhysioNet, with checkpointing."""
    N = len(metadata)

    if offset > 0 and signals_path.exists():
        signals = np.load(signals_path)["signals"]
        assert signals.shape == (N, LEADS, SAMPLES), (
            f"Checkpoint shape {signals.shape} != expected ({N}, {LEADS}, {SAMPLES})"
        )
        log.info("Resuming from index %d — loaded %s", offset, signals_path)
    else:
        signals = np.zeros((N, LEADS, SAMPLES), dtype=np.float32)

    bad: list[int] = []
    filenames = metadata["filename_lr"].to_list()

    for i, fname in enumerate(filenames[offset:]):
        idx = i + offset
        if idx % 100 == 0:
            log.info("Progress: %d / %d", idx, N)
        local_path = ptbxl_root / fname

        try:
            if (local_path.parent/(local_path.name+".hea")).exists(): #Hoping that this exists
                signal, _ = wfdb.rdsamp(str(local_path))
            else:
                pn_dir = f"ptb-xl/1.0.3/{Path(fname).parent.as_posix()}"
                signal, _ = wfdb.rdsamp(Path(fname).name, pn_dir=pn_dir)
            signals[idx] = signal.T.astype(np.float32)  # (S,L) → (L,S)
        except Exception as exc:
            log.warning("Record %d (%s): %s", idx, fname, exc)
            bad.append(idx)

        if (idx + 1) % save_every == 0:
            np.savez_compressed(signals_path, signals=signals)
            log.info("Checkpoint: %d / %d", idx + 1, N)

    log.info("Loaded %d / %d  |  failed: %d", N - len(bad), N, len(bad))
    if bad:
        log.warning("Failed indices: %s", bad)
    return signals, bad


def save_outputs(
    signals: np.ndarray,
    metadata: pl.DataFrame,
    processed_dir: Path,
) -> tuple[Path, Path]:
    """Write final npz + parquet to processed_dir."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    sig_path  = processed_dir / "signals_100hz.npz"
    meta_path = processed_dir / "metadata.parquet"
    np.savez_compressed(sig_path, signals=signals)
    metadata.write_parquet(meta_path, compression="zstd")
    log.info("Signals  → %s  (%.1f MB)", sig_path,  sig_path.stat().st_size / 1e6)
    log.info("Metadata → %s  (%.1f MB)", meta_path, meta_path.stat().st_size / 1e6)
    return sig_path, meta_path


# CLI args for modified runs - offset useful if you're downloading row by row

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and process PTB-XL dataset")
    p.add_argument("--raw-dir",    default="data/raw",       help="Raw data root")
    p.add_argument("--out-dir",    default="data/processed",  help="Processed output directory")
    p.add_argument("--offset",     type=int, default=0,       help="Resume from this record index")
    p.add_argument("--save-every", type=int, default=5000,    help="Checkpoint interval (records)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    project_root  = Path(__file__).resolve().parents[2]
    ptbxl_root    = project_root / args.raw_dir / "ptb-xl"
    processed_dir = project_root / args.out_dir
    signals_path  = processed_dir / "signals_100hz.npz"
    processed_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="collect"):
        mlflow.log_params({
            "offset":      args.offset,
            "save_every":  args.save_every,
            "sampling_hz": 100,
        })

        download_metadata(ptbxl_root)
        metadata = build_metadata(ptbxl_root)
        signals, bad = load_signals(
            metadata, ptbxl_root, args.offset, args.save_every, signals_path
        )
        sig_path, meta_path = save_outputs(signals, metadata, processed_dir)

        mlflow.log_metrics({
            "n_records":   len(metadata),
            "n_failed":    len(bad),
            "signals_mb":  sig_path.stat().st_size  / 1e6,
            "metadata_mb": meta_path.stat().st_size / 1e6,
        })
        mlflow.log_artifact(str(meta_path), artifact_path="data")

    log.info("Done.")


if __name__ == "__main__":
    main()
