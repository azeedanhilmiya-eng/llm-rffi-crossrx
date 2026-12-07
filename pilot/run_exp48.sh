#!/bin/bash
# 2026-12-03 (user: "要，先写登记"). Experiment 48, pre-registered in 千问实验记录.md (2026-12-03): diagnosis - NB0
# (experiment 46's NB without the shift augmentation) and TB (tiny B: B's spectral input, 4-layer Transformer, no
# augmentation, warm-up 200) on ManyRx and ManySig, 4 folds, seed 2023.
#   wait until experiment 47 (run_exp47.sh) has finished, so the two do not share the GPU;
#   0. self-check (all front ends incl. arm T's spectral input) - stop if it fails;
#   1. smoke: ManyRx NB0 and TB, 20 steps, fold 0 - stop if it fails;
#   2. ManyRx folds 0-3 x NB0, TB;  3. ManySig folds 0-3 x NB0, TB.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp48.sh >> logs/exp48.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp48.sh pilot/small_run3.py pilot/diag_fan_errors.py
while pgrep -f "bash pilot/run_exp47.sh" > /dev/null; do echo "== $(date) experiment 47 still running, waiting 5 min"; sleep 300; done
echo "== $(date) experiment 47 finished (or not running)"
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -2
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp48
mkdir -p $E/smoke $E/ManyRx $E/ManySig
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
ARGS_NB0="--arm B --shift_aug 0"
ARGS_TB="--arm T --shift_aug 0 --warmup 200"
# ---------------------------------------------------------------- 0. self-check
ready; echo "== $(date) self-check"
$PYQ pilot/small_run3.py --code $IB --workdir $E/smoke $ARGS_TB --round 0 --selfcheck_only || { echo "== FAIL self-check: stop"; exit 1; }
# ---------------------------------------------------------------- 1. smoke
for arm in NB0 TB; do
  if [ $arm = NB0 ]; then A=$ARGS_NB0; tag=smallB_ManyRx_w48_noaug_r0_s2023; else A=$ARGS_TB; tag=smallT_ManyRx_d64_noaug_r0_s2023; fi
  if [ ! -f $E/smoke/$tag.json ]; then
    ready; echo "== $(date) smoke $arm"
    $PYQ pilot/small_run3.py --code $IB --workdir $E/smoke $A --round 0 --max_steps 20 || { echo "== FAIL smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) smoke ok"
# ---------------------------------------------------------------- 2 / 3. training
train() {   # $1 = dataset, $2 = NB0 | TB, $3 = fold
  if [ $2 = NB0 ]; then A=$ARGS_NB0; tag=smallB_$1_w48_noaug_r$3_s2023; else A=$ARGS_TB; tag=smallT_$1_d64_noaug_r$3_s2023; fi
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag"
  $PYQ pilot/small_run3.py --code $IB --workdir $E/$1 --dataset $1 $A --round $3 --seed 2023 || echo "== FAIL $tag"
}
for r in 0 1 2 3; do for arm in NB0 TB; do train ManyRx $arm $r; done; done
echo "== $(date) MANYRX_DONE"
for r in 0 1 2 3; do for arm in NB0 TB; do train ManySig $arm $r; done; done
echo "== $(date) EXP48_DONE"
