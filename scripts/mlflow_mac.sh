"""
THis is for the mac env, if on windows, use the existing scripts
"""
set -euo pipefail

# Resolve project root (parent of this script's directory).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [ ! -f "mac-conda.yaml" ]; then
  echo "ERROR: mac-conda.yaml not found in ${PROJECT_ROOT}" >&2
  exit 1
fi

if ! command -v mlflow >/dev/null 2>&1; then
  echo "ERROR: 'mlflow' is not on PATH. Install it in your base env first:" >&2
  echo "  pip install 'mlflow>=2.13.0'" >&2
  exit 1
fi

BACKUP="conda.yaml.linux-backup"

cleanup() {
  if [ -f "${BACKUP}" ]; then
    mv "${BACKUP}" conda.yaml
    echo "[mlflow_mac] restored conda.yaml"
  fi
}
trap cleanup EXIT INT TERM

if [ -f conda.yaml ]; then
  cp conda.yaml "${BACKUP}"
fi
cp mac-conda.yaml conda.yaml
echo "[mlflow_mac] using mac-conda.yaml as conda.yaml for this run"

mlflow run . --env-manager conda "$@"
