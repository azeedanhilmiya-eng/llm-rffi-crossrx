#!/bin/bash
# 2026-12-03 (users: "看看能不能修第一个，不能的话就先开始后面的进展", "要找到泛化能力强的方法"). Experiment 47 = M1b,
# pre-registered in 千问实验记录.md (2026-12-03, with the supplement of the same day): two single changes of arm B of
# experiment 46 - arm A (input not unit-normalised + a log-power channel) and arm R (smooth receiver-response
# perturbation + consistency) - on ManyRx, and arms B / A / R on ManySig as the independent confirmation. Seed 2023.
#   0. self-check (front end B / A vs numpy, perturbation) - stop if it fails;
#   1. smoke: ManyRx arms A, R and ManySig arm B, 20 steps, fold 0 - stop if it fails;
#   2. ManyRx folds 0-3 x arms A, R (arm B = experiment 46, not rerun);
#   3. ManySig folds 0-3 x arms B, A, R.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp47.sh >> logs/exp47.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp47.sh pilot/small_run2.py pilot/diag_fan_errors.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -2
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp47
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
# ---------------------------------------------------------------- 0. self-check
ready; echo "== $(date) self-check"
$PYQ pilot/small_run2.py --code $IB --workdir $E/smoke --arm R --round 0 --selfcheck_only || { echo "== FAIL self-check: stop"; exit 1; }
# ---------------------------------------------------------------- 1. smoke
smoke() {   # $1 = dataset, $2 = arm
  if [ ! -f $E/smoke/small$2_$1_w48_saug_r0_s2023.json ]; then
    ready; echo "== $(date) smoke $1 arm $2"
    $PYQ pilot/small_run2.py --code $IB --workdir $E/smoke --dataset $1 --arm $2 --round 0 --max_steps 20 || { echo "== FAIL smoke $1 $2: stop"; exit 1; }
  fi
}
smoke ManyRx A; smoke ManyRx R; smoke ManySig B
echo "== $(date) smoke ok"
# ---------------------------------------------------------------- 2 / 3. training
train() {   # $1 = dataset, $2 = arm, $3 = fold
  tag=small$2_$1_w48_saug_r$3_s2023
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag"
  $PYQ pilot/small_run2.py --code $IB --workdir $E/$1 --dataset $1 --arm $2 --round $3 --seed 2023 || echo "== FAIL $tag"
}
for r in 0 1 2 3; do for arm in A R; do train ManyRx $arm $r; done; done
echo "== $(date) MANYRX_DONE"
for r in 0 1 2 3; do for arm in B A R; do train ManySig $arm $r; done; done
echo "== $(date) EXP47_DONE"
