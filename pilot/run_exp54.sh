#!/bin/bash
# 2026-12-03 (user: "写登记", "开始写代码"). Experiment 54, pre-registered in 千问实验记录.md: TW (state-balanced
# loss, x 0.5), TP (prototype anchoring, lambda 0.5), TWP (both) on top of TA (arm T + shift augmentation 0.5 +
# warm-up 200), ManyRx folds 0-3, seed 2023, small_run5.py. TA itself is experiment 50's (not rerun).
#   1. wait until no small_run / diag job is running;  2. self-check;  3. smoke TW, TP, TWP (fold 0, 20 steps);
#   4. folds 0-3 x TW, TP, TWP.  Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp54.sh >> logs/exp54.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp54.sh pilot/small_run5.py pilot/resync_eval.py pilot/fresh_data2.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag52.py|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp54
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
args() {   # $1 = TW | TP | TWP -> ARGS, TAGP
  case $1 in
    TW)  ARGS="$BASE --state_weight 0.5";             TAGP=smallT_ManyRx_d64_saug_sw05 ;;
    TP)  ARGS="$BASE --proto 0.5";                    TAGP=smallT_ManyRx_d64_saug_pp05 ;;
    TWP) ARGS="$BASE --state_weight 0.5 --proto 0.5"; TAGP=smallT_ManyRx_d64_saug_sw05_pp05 ;;
  esac
}
ready; echo "== $(date) exp54 self-check"
$PYQ pilot/small_run5.py --code $IB --workdir $E/smoke $BASE --round 0 --selfcheck_only || { echo "== FAIL exp54 self-check: stop"; exit 1; }
for arm in TW TP TWP; do
  args $arm
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp54 smoke $arm"
    $PYQ pilot/small_run5.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp54 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp54 smoke ok"
for r in 0 1 2 3; do
  for arm in TW TP TWP; do
    args $arm; tag=${TAGP}_r${r}_s2023
    if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $arm $tag"
    $PYQ pilot/small_run5.py --code $IB --workdir $E/ManyRx --dataset ManyRx $ARGS --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP54_DONE"
