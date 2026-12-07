#!/bin/bash
# 2026-12-03 ~22:05 (user: "开始"). Experiment 52, pre-registered in 千问实验记录.md: inference-only sensitivity of TA
# (experiment 50) and T0 (experiment 48) to physical perturbations, ManyRx folds 0-3. No training.
# Waits until no small_run / diag52 job is running; stops at the first failed fold (self-checks are inside diag52.py).
# Nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp52.sh >> logs/exp52.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp52.sh pilot/diag52.py pilot/small_run4.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag52.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF
for r in 0 1 2 3; do
  if [ -f runs/exp52/ManyRx/diag52_r$r.json ]; then echo "== skip fold $r (done)"; continue; fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  while [ "$used" -ge 20000 ]; do echo "== $(date) GPU busy (${used} MiB), waiting 5 min"; sleep 300; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); done
  echo "== $(date) diag52 fold $r"
  $PYQ pilot/diag52.py --code $IB --out runs/exp52/ManyRx --round $r || { echo "== FAIL diag52 fold $r: stop"; exit 1; }
done
echo "== $(date) EXP52_DONE"
