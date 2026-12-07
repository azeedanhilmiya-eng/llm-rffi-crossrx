#!/bin/bash
# 2026-12-07 16:5x (experiment 83, report-only addition; user "先量 B210 畸变"): per-window CFO (the training front end's
# lag-20 / lag-80 estimator) of every window of the training data, days 1-2, all 32 receivers; numpy only, no model, no GPU.
# exp83_cfo.py imports exp83_measure.py. Output runs/exp83/exp83_cfo_day{1,2}.npz; refuses to overwrite; nothing is deleted.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp83cfo start"
md5sum pilot/q1205_09_exp83cfo.sh pilot/exp83_cfo.py pilot/exp83_measure.py
[ "$(md5sum pilot/exp83_cfo.py | cut -c1-8)" = c8fe46ec ] || { echo "== exp83_cfo.py is not c8fe46ec: stop"; exit 1; }
[ "$(md5sum pilot/exp83_measure.py | cut -c1-8)" = 9033b41c ] || { echo "== exp83_measure.py is not 9033b41c: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python
$PYQ pilot/exp83_cfo.py --data $R/baselines/train/IB-RFF/dataset/ManyRx/non_equalized --days 1 2 --out runs/exp83 || echo "== FAIL exp83cfo"
echo "== $(date) EXP83CFO_DONE"
