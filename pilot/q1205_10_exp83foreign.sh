#!/bin/bash
# 2026-12-07 17:0x (experiment 83, report-only follow-up): resolved CFO (lag-80 with lag-20 ambiguity resolution) and a
# CFO-free nearest-centroid label check for every window of the training data, days 1-2, all 32 receivers; numpy only.
# exp83_foreign.py imports exp83_measure.py. Output runs/exp83/exp83_foreign_day{1,2}.npz; refuses to overwrite.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp83foreign start"
md5sum pilot/q1205_10_exp83foreign.sh pilot/exp83_foreign.py pilot/exp83_measure.py
[ "$(md5sum pilot/exp83_foreign.py | cut -c1-8)" = d97d95e6 ] || { echo "== exp83_foreign.py is not d97d95e6: stop"; exit 1; }
[ "$(md5sum pilot/exp83_measure.py | cut -c1-8)" = 9033b41c ] || { echo "== exp83_measure.py is not 9033b41c: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python
$PYQ pilot/exp83_foreign.py --data $R/baselines/train/IB-RFF/dataset/ManyRx/non_equalized --days 1 2 --out runs/exp83 || echo "== FAIL exp83foreign"
echo "== $(date) EXP83FOREIGN_DONE"
