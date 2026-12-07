#!/bin/bash
# 2026-12-03 ~23:28 (user: "写登记", "开始写代码"). Experiment 55 part A, pre-registered in 千问实验记录.md: inference-only
# causal test on TA fold 1 (suppress the -7 MHz sub-band of the test windows). No training. Nothing is overwritten.
# usage (in R):  nohup bash pilot/run_exp55a.sh >> logs/exp55a.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp55a.sh pilot/diag55.py pilot/small_run4.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5" > /dev/null; do echo "== $(date) another job is running, waiting 1 min"; sleep 60; done
$R/env/qwen/bin/python pilot/diag55.py --code $R/baselines/train/IB-RFF --out runs/exp55/A --round 1 || { echo "== FAIL diag55"; exit 1; }
echo "== $(date) EXP55A_DONE"
