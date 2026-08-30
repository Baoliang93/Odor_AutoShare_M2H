#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
MODE="${1:-full}"
if [[ "$MODE" != "full" && "$MODE" != "smoke" ]]; then
  echo "Usage: bash run_autoshare_v2.sh [smoke|full]" >&2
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
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-set}"
python -c "import numpy, pandas, rdkit, sklearn, torch, yaml; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m pytest -q tests
python scripts/01_prepare_data.py
if [[ "$MODE" == "smoke" ]]; then
  python scripts/02_train_autoshare.py --smoke
  python scripts/03_summarize.py
  python scripts/04_audit.py --smoke
else
  python scripts/02_train_autoshare.py
  python scripts/03_summarize.py
  python scripts/04_audit.py
fi
echo "Completed: $ROOT_DIR/results/autoshare_v2"
