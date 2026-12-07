#!/bin/bash
# 2026-12-04 (user: "把平移增强的效果融入到网络架构中去变成我们的贡献", "先跑"). Experiment 57, pre-registered in
# 千问实验记录.md (~00:17): arm E = TinyE (stride-1 tokens on raw IQ, relative-position attention, mean readout),
# small_run7.py. TE = no augmentation, TEA = shift augmentation 0.5 (as TA). ManyRx folds 0-3, seed 2023.
# T0 (experiment 48) and TA (experiment 50) are not rerun.
#   1. wait until no small_run / diag job is running;  2. smoke TE, TEA (fold 0, 20 steps; the start-up self-checks
#   of arm E run here: parameter count, token shift equality);  3. folds 0-3 x TE, then folds 0-3 x TEA.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp57.sh >> logs/exp57.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp57.sh pilot/small_run7.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp57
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
args() {   # $1 = TE | TEA -> ARGS, TAGP
  case $1 in
    TE)  ARGS="--arm E --shift_aug 0 --warmup 200";   TAGP=smallE_ManyRx_d64_noaug ;;
    TEA) ARGS="--arm E --shift_aug 0.5 --warmup 200"; TAGP=smallE_ManyRx_d64_saug ;;
  esac
}
for arm in TE TEA; do
  args $arm
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp57 smoke $arm"
    $PYQ pilot/small_run7.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp57 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp57 smoke ok"
for arm in TE TEA; do
  for r in 0 1 2 3; do
    args $arm; tag=${TAGP}_r${r}_s2023
    if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $arm $tag"
    $PYQ pilot/small_run7.py --code $IB --workdir $E/ManyRx --dataset ManyRx $ARGS --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP57_DONE"
