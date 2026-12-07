#!/bin/bash
# 2026-12-03 18:15 (user: "你不需要每次都用两个数据集啊……有一个数据集起效果了再用另一个数据集测试啊"). Replaces
# run_exp47.sh (its scheduler process is stopped by hand before this starts; the training it had started finishes on
# its own) and run_exp48.sh (never started). ManyRx only:
#   1. wait until no small_run2.py training is running;
#   2. experiment 47, ManyRx: arms A, R x folds 0-3, commands identical to run_exp47.sh (finished runs skip);
#   3. experiment 48, ManyRx: self-check, smoke NB0 / TB, then NB0, TB x folds 0-3, commands identical to run_exp48.sh.
# ManySig runs only later, for a method that passed on ManyRx (separate script).
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_queue_1203.sh >> logs/queue_1203.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_queue_1203.sh pilot/small_run2.py pilot/small_run3.py pilot/diag_fan_errors.py
if pgrep -f "bash pilot/run_exp47.sh" > /dev/null; then echo "== run_exp47.sh is still running: stop it first"; exit 1; fi
while pgrep -f "pilot/small_run2.py" > /dev/null; do echo "== $(date) a small_run2.py training is still running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---------------------------------------------------------------- experiment 47, ManyRx part
E=$R/runs/exp47
for r in 0 1 2 3; do
  for arm in A R; do
    tag=small${arm}_ManyRx_w48_saug_r${r}_s2023
    if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $tag"
    $PYQ pilot/small_run2.py --code $IB --workdir $E/ManyRx --dataset ManyRx --arm $arm --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP47_MANYRX_DONE"
# ---------------------------------------------------------------- experiment 48, ManyRx only
E=$R/runs/exp48
mkdir -p $E/smoke $E/ManyRx
ARGS_NB0="--arm B --shift_aug 0"
ARGS_TB="--arm T --shift_aug 0 --warmup 200"
ready; echo "== $(date) exp48 self-check"
$PYQ pilot/small_run3.py --code $IB --workdir $E/smoke $ARGS_TB --round 0 --selfcheck_only || { echo "== FAIL exp48 self-check: stop"; exit 1; }
for arm in NB0 TB; do
  if [ $arm = NB0 ]; then A=$ARGS_NB0; tag=smallB_ManyRx_w48_noaug_r0_s2023; else A=$ARGS_TB; tag=smallT_ManyRx_d64_noaug_r0_s2023; fi
  if [ ! -f $E/smoke/$tag.json ]; then
    ready; echo "== $(date) exp48 smoke $arm"
    $PYQ pilot/small_run3.py --code $IB --workdir $E/smoke $A --round 0 --max_steps 20 || { echo "== FAIL exp48 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp48 smoke ok"
for r in 0 1 2 3; do
  for arm in NB0 TB; do
    if [ $arm = NB0 ]; then A=$ARGS_NB0; tag=smallB_ManyRx_w48_noaug_r${r}_s2023; else A=$ARGS_TB; tag=smallT_ManyRx_d64_noaug_r${r}_s2023; fi
    if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $tag"
    $PYQ pilot/small_run3.py --code $IB --workdir $E/ManyRx --dataset ManyRx $A --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP48_MANYRX_DONE"
