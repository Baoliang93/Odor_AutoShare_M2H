#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
MODE="${1:-full}"
if [[ "$MODE" != "full" && "$MODE" != "smoke" ]]; then
  echo "Usage: bash run_tm5_validation.sh [smoke|full]" >&2
  exit 2
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != "ordor" ]]; then
  echo "Activate the ordor Conda environment first." >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR/src"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n1 | cut -d, -f1 | tr -d ' ')"
  export CUDA_VISIBLE_DEVICES
fi

MODELS=(human_only naive_pool fixed_tm5_real fixed_tm5_no_mouse fixed_tm5_within_shuffle fixed_tm5_global_shuffle)
if [[ "$MODE" == "smoke" ]]; then
  RESULTS="results/tm5_validation_smoke"
  SEEDS=(11)
  SMOKE_ARG=(--smoke)
else
  RESULTS="results/tm5_validation"
  SEEDS=(11 23 37 53 71)
  SMOKE_ARG=()
fi

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-set}"
python -m pytest -q tests
python scripts/01_prepare_data.py
python scripts/02_train_autoshare.py "${SMOKE_ARG[@]}" \
  --models "${MODELS[@]}" --splits double_cold --seeds "${SEEDS[@]}" --results-dir "$RESULTS"
python scripts/03_summarize.py --results-dir "$RESULTS"
python scripts/04_audit.py "${SMOKE_ARG[@]}" \
  --models "${MODELS[@]}" --splits double_cold --seeds "${SEEDS[@]}" --results-dir "$RESULTS"
echo "TM5 validation completed: $ROOT_DIR/$RESULTS"
