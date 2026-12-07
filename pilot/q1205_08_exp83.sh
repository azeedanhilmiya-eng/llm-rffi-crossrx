#!/bin/bash
# 2026-12-07 16:5x (experiment 83, pre-registered in 千问实验记录.md at 16:30; user "先量 B210 畸变"): per-window measurements
# on the training data (IB-RFF non_equalized ManyRx, days 1-2, all 32 receivers); numpy only, no model, no GPU.
# exp83_measure.py with resync_eval.py and fresh_data2.py (already in pilot/). Output runs/exp83/exp83_day{1,2}.npz; the script
# refuses to overwrite; nothing is deleted. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp83 start"
md5sum pilot/q1205_08_exp83.sh pilot/exp83_measure.py pilot/resync_eval.py pilot/fresh_data2.py
[ "$(md5sum pilot/exp83_measure.py | cut -c1-8)" = 9033b41c ] || { echo "== exp83_measure.py is not 9033b41c: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python
mkdir -p runs/exp83
$PYQ pilot/exp83_measure.py --data $R/baselines/train/IB-RFF/dataset/ManyRx/non_equalized --days 1 2 --out runs/exp83 || echo "== FAIL exp83"
echo "== $(date) EXP83_DONE"
