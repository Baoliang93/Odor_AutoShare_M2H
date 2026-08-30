#!/usr/bin/env bash
set -euo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate ordor
cd /home/zly/siyi/baoliang/M2OR_AutoShare_OR_v2
bash run_tm5_validation.sh full 2>&1 | tee tm5_validation_full.log
