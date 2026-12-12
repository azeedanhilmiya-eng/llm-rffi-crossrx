#!/bin/bash
# 2026-12-08 (experiment 100, registered in 千问实验记录.md before running): hierarchical drift CFO evidence (dmc_h.py),
# inference only, on the CFO-removed WiSig ManyRx backbones (runs/exp89/ManyRx_cfr2, folds 0-3) and the shrinkage backbones
# (runs/exp96/ManyRx, fold 0). Nothing is deleted or overwritten.   Start: nohup bash pilot/q1208_exp100.sh > runs/exp100/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp100 start"
md5sum pilot/q1208_exp100.sh pilot/dmc_h.py pilot/exp100_wisig.py pilot/cfo_shrink.py pilot/em_anchor.py
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
[ "$(md5sum pilot/exp100_wisig.py | cut -c1-8)" = 17e9fa5a ] || { echo "== exp100_wisig.py is not 17e9fa5a: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp100
mkdir -p $O/cfr2 $O/shrink
sr() { case $1 in 0) echo "1-10";; 1) echo "6-40";; 2) echo "3-20";; 3) echo "3-20";; esac; }
name() { if [ $1 = P ]; then echo "smallP_ManyRx_d64_noaug_osup_pk9sr$(sr $2)_r$2_s2023"; else echo "smallT_ManyRx_d64_noaug_r$2_s2023"; fi; }
ev() {  # $1 arm, $2 fold, $3 backbone dir, $4 out dir
  local t=$(name $1 $2)
  [ -f "$4/h_$t.json" ] && { echo "== skip $4/$t"; return; }
  echo "== $(date) $4 $t"
  $PYQ pilot/exp100_wisig.py --code $IB --dataset ManyRx --round $2 --seed 2023 --run_json $3/$t.json --probs $3/probs_$t.npz --out $4/h_$t.json 2>&1 | tail -6
}
for r in 0 1 2 3; do ev T $r runs/exp89/ManyRx_cfr2 $O/cfr2; ev P $r runs/exp89/ManyRx_cfr2 $O/cfr2; done
ev T 0 runs/exp96/ManyRx $O/shrink; ev P 0 runs/exp96/ManyRx $O/shrink
echo "== $(date) EXP100_DONE"
