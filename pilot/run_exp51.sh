#!/bin/bash
# 2026-12-03 22:00 (user: "你先跑manysig的一个种子"). Experiment 51, pre-registered in 千问实验记录.md: TA (arm T +
# shift augmentation, warm-up 200) and T0 (arm T, no augmentation) on ManySig, folds 0-3, seed 2023, with
# small_run4.py unchanged (experiment 50's code; its arm T is small_run3.py's).
#   1. wait until no small_run*.py training is running;  2. self-check (stop if it fails);
#   3. smoke: TA, ManySig fold 0, 20 steps (first small_run on ManySig; stop if it fails);  4. folds 0-3 x TA, T0.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp51.sh >> logs/exp51.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp51.sh pilot/small_run4.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run" > /dev/null; do echo "== $(date) a small_run training is still running, waiting 2 min"; sleep 120; done
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp51
mkdir -p $E/smoke $E/ManySig
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
ARGS_TA="--arm T --shift_aug 0.5 --warmup 200"
ARGS_T0="--arm T --shift_aug 0 --warmup 200"
# ---------------------------------------------------------------- 2. self-check
ready; echo "== $(date) exp51 self-check"
$PYQ pilot/small_run4.py --code $IB --workdir $E/smoke --dataset ManySig $ARGS_TA --round 0 --selfcheck_only || { echo "== FAIL exp51 self-check: stop"; exit 1; }
# ---------------------------------------------------------------- 3. smoke
if [ ! -f $E/smoke/smallT_ManySig_d64_saug_r0_s2023.json ]; then
  ready; echo "== $(date) exp51 smoke TA"
  $PYQ pilot/small_run4.py --code $IB --workdir $E/smoke --dataset ManySig $ARGS_TA --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp51 smoke: stop"; exit 1; }
fi
echo "== $(date) exp51 smoke ok"
# ---------------------------------------------------------------- 4. training
for r in 0 1 2 3; do
  for arm in TA T0; do
    if [ $arm = TA ]; then A=$ARGS_TA; tag=smallT_ManySig_d64_saug_r${r}_s2023; else A=$ARGS_T0; tag=smallT_ManySig_d64_noaug_r${r}_s2023; fi
    if [ -f $E/ManySig/$tag.json ]; then echo "== skip $tag (done)"; continue; fi
    ready; echo "== $(date) train $arm $tag"
    $PYQ pilot/small_run4.py --code $IB --workdir $E/ManySig --dataset ManySig $A --round $r --seed 2023 || echo "== FAIL $tag"
  done
done
echo "== $(date) EXP51_DONE"
