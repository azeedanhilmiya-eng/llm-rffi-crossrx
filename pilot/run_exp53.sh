#!/bin/bash
# 2026-12-03 ~22:10 (user: "先查频偏"). Experiment 53, pre-registered in 千问实验记录.md: per-window CFO of the WiSig
# test sets (ManyRx, ManySig; 4 folds; CR and CRD), no training, no GPU. Nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp53.sh >> logs/exp53.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp53.sh pilot/cfo53.py pilot/small_run4.py
$R/env/qwen/bin/python pilot/cfo53.py --code $R/baselines/train/IB-RFF --out runs/exp53 || { echo "== FAIL cfo53"; exit 1; }
echo "== $(date) EXP53_DONE"
