# Automated Cardiac Diagnosis from ECG Signals Using Deep Neural Networks

**Team:** Arrhythmia Analytics  
**Dataset:** PTB-XL — 21,799 clinical 12-lead ECGs (PhysioNet)  
**Task:** Multi-label classification of 5 cardiac superclasses from raw waveform data

---

## Project Overview

This project builds a series of progressively more capable 1-D deep learning models to classify ECG signals into five diagnostic categories:

| Label | Description |
|---|---|
| `NORM` | Normal ECG |
| `MI` | Myocardial Infarction |
| `STTC` | ST/T Change |
| `CD` | Conduction Disturbance |
| `HYP` | Hypertrophy |


---

## Setup

### 1. Create the conda environment

```bash
conda env create -f conda.yaml
conda activate dl_env
```

To update after adding packages to `conda.yaml`:

```bash
conda env update -f conda.yaml --prune
```

### 2. (Optional) Run via MLflow Projects

MLflow will create and manage the conda env automatically:

```bash
pip install mlflow>=2.13.0
mlflow run .
```

#### macOS / Apple Silicon

`conda.yaml` pins `pytorch-cuda=12.4` for the Linux/CUDA team, which fails to
solve on `osx-arm64`. A Mac-friendly env file is provided at `mac-conda.yaml`
(no `nvidia` channel, no `pytorch-cuda`; PyTorch uses the MPS backend
automatically). Use the wrapper script — it temporarily swaps `conda.yaml`
for the duration of the run and restores it on exit, so teammates' file is
never altered in a committed state:

```bash
pip install 'mlflow>=2.13.0'
scripts/mlflow_mac.sh -e notebook 
# Override the notebook:
scripts/mlflow_mac.sh -e notebook -P notebook=notebooks/03_baseline_resnet.ipynb
# Any other entry point works too:
scripts/mlflow_mac.sh -e train -P model_name=xresnet1d101 -P run_name=xresnet-mac-v1
```

The script forwards every flag after the script name straight to
`mlflow run . --env-manager conda`.

### 2. Start the MLflow tracking UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db # important otherwise it will default to file suystem and fragment results.
# Open http://localhost:5000
```
---

## Running the Pipeline


### Stage 1 — Data Collection

Downloads PTB-XL from PhysioNet into `data/raw/`.

```bash
mlflow run . -e collect -P data_dir=data/raw -P sampling_rate=100
```

### Stage 2 — Feature Engineering

Normalises signals, encodes labels, writes stratified splits to `data/processed/`.

```bash
mlflow run . -e featurize -P raw_dir=data/raw -P out_dir=data/processed
python .\scripts\compute_norm_stats.py

```

### Stage 3 — Training

Trains any model registered in `src/models/registry.py`. All hyperparameters, metrics, and the model artifact are logged to MLflow automatically.

```bash
python scripts/train_all.py 

```
Note the optional flags: --only xresnet1d101_eca_attnpool --experiment normalisedRun


### Stage 4 — Evaluation

Re-evaluates a specific run on the test split and logs metrics back to that run.

```bash
python scripts/evaluate_all.py
```

### Stage 5 — Inference

Loads the registered champion model and classifies new ECG files.

```bash
mlflow run . -e infer \
  -P model_uri=models:/xresnet1d101@champion \
  -P input_path=data/raw/sample.wfdb \
  -P output_path=artifacts/predictions.csv
```

---
## MLflow & Model Management

### Experiment Structure

All runs land in the `ecg-classification` experiment (configurable in `configs/train.yaml`). The MLflow UI lets you sort, filter, and compare runs by any logged metric.

### What gets logged per run

| Type | Examples |
|---|---|
| Parameters | `model_name`, `lr`, `epochs`, `batch_size`, `scheduler` |
| Metrics (per epoch) | `train_loss`, `val_loss`, `val_auroc_macro`, `val_auroc_<class>` |
| Artifacts | Model weights, confusion matrix, per-class AUROC plot |
| Tags | `team`, `dataset`, `git_commit` |

### Model Registry & Aliases

Every successful training run registers the model by name (e.g., `baseline_resnet`, `xresnet1d101`). Versions auto-increment. Aliases provide stable pointers:

| Alias | Meaning |
|---|---|
| `@champion` | Current best model across all versions |
| `@staging` | Candidate being evaluated |

Update the champion via the MLflow UI or:

```python
from mlflow import MlflowClient
MlflowClient().set_registered_model_alias("xresnet1d101", "champion", version=3)
```

Inference always loads by alias — never by hardcoded version number:

```python
model = mlflow.pyfunc.load_model("models:/xresnet1d101@champion")
```

### Comparing models across notebooks

Use `notebook 07_model_comparison.ipynb` to query all runs programmatically:

```python
runs = mlflow.search_runs(experiment_names=["ecg-classification"])
```

---

## Key Design Decisions

**Notebooks are for prototyping, `src/` is for production.**  
Build and validate in a notebook. Once a model trains reliably, migrate the architecture into `src/models/<name>.py` and register it. The notebook remains as documentation of the exploration process.

**One MLproject, many models.**  
The `train` entrypoint accepts `model_name` as a parameter. Adding a model is a one-file change in `src/models/` — no new scripts or entry points needed.

**Splits are deterministic, not committed.**  
The split seed and stratification logic live in `configs/features.yaml` (committed). The actual split files are regenerated by `featurize`. This prevents accidental data leakage while keeping the split reproducible by anyone with the config.

---

## References

1. Strodthoff et al. — *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*
2. Atwa et al. — *Interpretable Deep Learning Models for Arrhythmia Classification*
3. Schots et al. — *Deep learning for electrocardiogram interpretation: Bench to bedside*
4. Nguyen et al. — *ECG-Soup: Harnessing Multi-Layer Synergy for ECG Foundation Models*
5. Cai et al. — *SuPreME: A Supervised Pre-training Framework for Multimodal ECG Representation Learning*
6. PTB-XL Dataset — https://physionet.org/content/ptb-xl/1.0.3/
