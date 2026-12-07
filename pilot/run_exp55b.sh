#!/bin/bash
# 2026-12-03 ~23:28 (user: "写登记", "开始写代码"). Experiment 55 part B, pre-registered in 千问实验记录.md (runs only
# after part A's E1 holds): TR (reliability input), TS (random sub-band suppression, p 0.5), TRS (both) on top of TA
# (arm T + shift augmentation 0.5 + warm-up 200), ManyRx folds 0-3, seed 2023, small_run6.py. TA is experiment 50's.
#   1. wait until no other job is running;  2. self-check;  3. smoke TR, TS, TRS (fold 0, 20 steps; stop if one fails);
#   4. folds 0-3 x TR, TS, TRS.  Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp55b.sh >> logs/exp55b.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp55b.sh pilot/small_run6.py pilot/resync_eval.py pilot/fresh_data2.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp55
mkdir -p $E/smoke $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
BASE="--arm T --shift_aug 0.5 --warmup 200"
args() {   # $1 = TR | TS | TRS -> ARGS, TAGP
  case $1 in
    TR)  ARGS="$BASE --rel_embed";                 TAGP=smallT_ManyRx_d64_saug_re ;;
    TS)  ARGS="$BASE --band_drop 0.5";             TAGP=smallT_ManyRx_d64_saug_bd05 ;;
    TRS) ARGS="$BASE --rel_embed --band_drop 0.5"; TAGP=smallT_ManyRx_d64_saug_re_bd05 ;;
  esac
}
ready; echo "== $(date) exp55b self-check"
$PYQ pilot/small_run6.py --code $IB --workdir $E/smoke $BASE --round 0 --selfcheck_only || { echo "== FAIL exp55b self-check: stop"; exit 1; }
for arm in TR TS TRS; do
  args $arm
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp55b smoke $arm"
    $PYQ pilot/small_run6.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp55b smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp55b smoke ok"
for r in 0 1 2 3; do
  for arm in TR TS TRS; do
    args $arm; tag=${TAGP}_r${r}_s2023
    if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $arm $tag"
    $PYQ pilot/small_run6.py --code $IB --workdir $E/ManyRx --dataset ManyRx $ARGS --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP55B_DONE"
