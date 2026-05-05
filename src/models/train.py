"""
Generic model trainer with command line params for running specific model.
python src/models/train.py --model-name baseline_resnet
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Allow running as `python src/models/train.py` from the project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import PTBXLDataset, SUPERCLASSES
from src.models.registry import build_model
import src.models.resnet              # "baseline_resnet"
import src.models.resnet_attention   # "resnet_attention"
import src.models.lstm               # "lstm"
import src.models.lstm_attention     # "lstm_attention"
import src.models.xresnet1d101       # "xresnet1d101"
import src.models.xresnet1d101_attn  # "xresnet1d101_eca", "xresnet1d101_eca_crosslead", "xresnet1d101_attnpool", "xresnet1d101_eca_attnpool"

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.WARNING,
)
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def train_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler:    torch.amp.GradScaler,
    use_amp:   bool,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float = 0.0,
) -> float:

    model.train()
    total_loss = 0.0

    for signals, labels in loader:
        signals, labels = signals.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
            logits = model(signals)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()

        if grad_clip > 0.0:

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * len(signals)

    return total_loss /len(loader.dataset)


@torch.no_grad()
def eval_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    use_amp:   bool,
) -> tuple[float, float, np.ndarray]:
 
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for signals, labels in loader:
        signals, labels = signals.to(DEVICE), labels.to(DEVICE)

        with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
            logits = model(signals)
            loss   = criterion(logits, labels)

        total_loss += loss.item() *len(signals)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_score = np.concatenate(all_probs)
    y_true  = np.concatenate(all_labels)

    per_class_auroc = roc_auc_score(y_true, y_score, average=None)
    macro_auroc = float(per_class_auroc.mean())

    return total_loss/len(loader.dataset), macro_auroc, per_class_auroc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an ECG classification model")
    p.add_argument("--model-name", default="baseline_resnet",
                   help="Key in MODEL_REGISTRY (src/models/registry.py)")
    p.add_argument("--config",     default="configs/train.yaml")
    p.add_argument("--data-dir",   default="data/processed")
    p.add_argument("--experiment", default="ecg-classification")
    p.add_argument("--run-name",   default="",
                   help="Human-readable MLflow run name (auto-generated if empty)")
    return p.parse_args()


def train_one_run(
    cfg:        dict,
    model_name: str,
    run_name:   str = "",
    data_dir:   str = "data/processed",
    experiment: str = "ecg-classification",
) -> dict:
    project_root = Path(__file__).resolve().parents[2]
    mlflow.set_tracking_uri(f"sqlite:///{project_root / 'mlflow.db'}")

    t         = cfg["training"]
    use_amp   = t["mixed_precision"] and DEVICE.type == "cuda"
    grad_clip = t.get("grad_clip", 0.0)

    data_path = project_root / data_dir
    train_ds  = PTBXLDataset(data_path, split="train")
    val_ds    = PTBXLDataset(data_path, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=t["batch_size"],
        shuffle=True, num_workers=t["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=t["batch_size"] * 2,
        shuffle=False, num_workers=t["num_workers"], pin_memory=True,
    )

    log.info("Train: %d  |  Val: %d  |  Device: %s", len(train_ds), len(val_ds), DEVICE)


    model    = build_model(model_name, cfg.get("model", {})).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model: %s  |  Parameters: %s", model_name, f"{n_params:,}")


    pos_weight = train_ds.pos_weight.to(DEVICE)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
    )

    scheduler_name   = t.get("scheduler", "onecycle")
    warmup_pct       = t.get("warmup_pct", 0.3)
    scheduler_per_batch = False  # True → step inside train_epoch (per batch)

    if scheduler_name == "onecycle":
        # OneCycleLR implements the warmup
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=t["learning_rate"],
            steps_per_epoch=len(train_loader),
            epochs=t["epochs"],
            pct_start=warmup_pct,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=1e4,
        )
        scheduler_per_batch = True
    elif scheduler_name == "cosine": # default to simple cosine annealing (LSTM seems to like this)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t["epochs"]
        )
    else:
        scheduler = None

    scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)

    mlflow.set_experiment(experiment)
    run_name = run_name or f"{model_name}_{time.strftime('%m%d_%H%M')}"

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.log_params({
            "model_name":      model_name,
            "epochs":          t["epochs"],
            "batch_size":      t["batch_size"],
            "learning_rate":   t["learning_rate"],
            "weight_decay":    t["weight_decay"],
            "optimizer":       "adamw",
            "scheduler":       scheduler_name,
            "warmup_pct":      warmup_pct if scheduler_name == "onecycle" else 0.0,
            "grad_clip":       grad_clip,
            "mixed_precision": use_amp,
            "n_params":        n_params,
            "device":          str(DEVICE),
            **{f"model_{k}": v for k, v in cfg.get("model", {}).items()},
        })
        mlflow.set_tags(cfg.get("mlflow", {}).get("tags", {}))

        best_auroc   = 0.0
        best_state   = None
        patience_ctr = 0
        per_class    = None

        for epoch in range(1, t["epochs"] + 1):
            t0 = time.time()

            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, scaler, use_amp,
                scheduler=scheduler if scheduler_per_batch else None,
                grad_clip=grad_clip,
            )
            val_loss, macro_auroc, per_class = eval_epoch(
                model, val_loader, criterion, use_amp
            )

            if scheduler is not None and not scheduler_per_batch:
                scheduler.step()

            elapsed = time.time() - t0

            metrics: dict[str, float] = {
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "val_auroc":  macro_auroc,
                "lr":         optimizer.param_groups[0]["lr"],
            }
            for sc, auc in zip(SUPERCLASSES, per_class):
                metrics[f"val_auroc_{sc}"] = float(auc)

            mlflow.log_metrics(metrics, step=epoch)

            log.info(
                "Epoch %3d/%d | train %.4f  val %.4f | AUROC %.4f | %.1fs",
                epoch, t["epochs"], train_loss, val_loss, macro_auroc, elapsed,
            )

            if macro_auroc > best_auroc:
                best_auroc   = macro_auroc
                patience_ctr = 0
                best_state   = {k: v.cpu().clone()
                                for k, v in model.state_dict().items()}
                log.info("  ↑ New best val AUROC: %.4f", best_auroc)
            else:
                patience_ctr += 1
                if patience_ctr >= t["early_stopping_patience"]:
                    log.info("Early stopping triggered at epoch %d.", epoch)
                    break

        model.load_state_dict(best_state)
        mlflow.log_metric("best_val_auroc", best_auroc)

        if cfg.get("mlflow", {}).get("log_model", True):
            mlflow.pytorch.log_model(
                model, artifact_path="model",
                registered_model_name=model_name,
            )

        log.info("Run ID        : %s", run.info.run_id)
        log.info("Best val AUROC: %.4f", best_auroc)
        log.info("Per-class     : %s",
                 {sc: f"{auc:.4f}" for sc, auc in zip(SUPERCLASSES, per_class)})

        return {
            "run_id":          run.info.run_id,
            "best_val_auroc":  best_auroc,
            "per_class_auroc": {sc: float(auc)
                                for sc, auc in zip(SUPERCLASSES, per_class)},
        }


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((project_root / args.config).read_text())

    train_one_run(
        cfg=cfg,
        model_name=args.model_name,
        run_name=args.run_name,
        data_dir=args.data_dir,
        experiment=args.experiment,
    )


if __name__ == "__main__":
    main()
