#!/bin/bash
# 2026-12-08 (experiment 94, registered in 千问实验记录.md before running): inference-only CFO sensitivity of B0 / B2
# (runs/exp80w ManyRx weights, folds 0-3) and natural CFO deviations (diag94.py). Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp94.sh > runs/exp94/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp94 start"
md5sum pilot/q1208_exp94.sh pilot/diag94.py pilot/dmc2.py pilot/small_run25.py pilot/exp80_modules2.py
[ "$(md5sum pilot/diag94.py | cut -c1-8)" = 68826ca4 ] || { echo "== diag94.py is not 68826ca4: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/dmc2.py | cut -c1-8)" = eb28fe8f ] || { echo "== dmc2.py is not eb28fe8f: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/diag9" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF
for r in 0 1 2 3; do
  [ -f runs/exp94/diag94_r$r.json ] && { echo "== skip fold $r"; continue; }
  echo "== $(date) diag94 fold $r"
  $PYQ pilot/diag94.py --code $IB --round $r --out runs/exp94 || { echo "== FAIL diag94 fold $r: stop"; exit 1; }
done
echo "== $(date) EXP94_DONE"
