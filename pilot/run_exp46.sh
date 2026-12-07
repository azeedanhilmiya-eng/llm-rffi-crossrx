#!/bin/bash
# 2026-12-03 (user: "让网络比 B 和 C"). Experiment 46 = M1, pre-registered in 千问实验记录.md (2026-12-03): small
# frequency-axis CNN on experiment 45's B or C input, shift augmentation, ManyRx seed 2023, 4 folds x 2 arms.
#   0. front-end self-check (torch vs exp45 numpy, both arms) - stop if it fails;
#   1. smoke: both arms, 20 steps, fold 0 - stop if it fails;
#   2. folds 0-3 x arms B, C.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp46.sh >> logs/exp46.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp46.sh pilot/small_run.py pilot/diag_fan_errors.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -2
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp46
mkdir -p $E/smoke
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---------------------------------------------------------------- 0. self-check
ready; echo "== $(date) front-end self-check"
$PYQ pilot/small_run.py --code $IB --workdir $E/smoke --arm C --round 0 --selfcheck_only || { echo "== FAIL self-check: stop"; exit 1; }
# ---------------------------------------------------------------- 1. smoke
for arm in B C; do
  if [ ! -f $E/smoke/small${arm}_w48_saug_r0_s2023.json ]; then
    ready; echo "== $(date) smoke arm $arm"
    $PYQ pilot/small_run.py --code $IB --workdir $E/smoke --arm $arm --round 0 --max_steps 20 || { echo "== FAIL smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) smoke ok"
# ---------------------------------------------------------------- 2. folds 0-3 x arms
for r in 0 1 2 3; do
  for arm in B C; do
    tag=small${arm}_w48_saug_r${r}_s2023
    if [ -f $E/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $tag"
    $PYQ pilot/small_run.py --code $IB --workdir $E --arm $arm --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP46_DONE"
