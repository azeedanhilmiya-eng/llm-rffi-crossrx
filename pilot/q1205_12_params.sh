#!/bin/bash
# 2026-12-07 17:2x (user "参数是多少"): parameter counts of the four baselines from their trained ManySig weights; no
# training, no data, CPU only. count_params.py; output runs/params/params.json (refuses to overwrite). Run by queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) params start"
md5sum pilot/q1205_12_params.sh pilot/count_params.py
[ "$(md5sum pilot/count_params.py | cut -c1-8)" = 2c9163a7 ] || { echo "== count_params.py is not 2c9163a7: stop"; exit 1; }
mkdir -p runs/params
CUDA_VISIBLE_DEVICES="" $R/env/qwen/bin/python pilot/count_params.py --ib_code $R/baselines/train/IB-RFF --out runs/params/params.json || echo "== FAIL params"
echo "== $(date) PARAMS_DONE"
