#!/bin/bash
# 2026-12-03 (user: "先判再登记", "开始写代码", "不用跑那么多种子，你先把方法选好"). Experiment 50 (M2), pre-registered
# in 千问实验记录.md and amended to seed 2023 only. ManyRx only, folds 0-3, seed 2023:
#   TA  = arm T + shift augmentation;  TD = arm D (3 delta-rule blocks + 1 Transformer layer), no augmentation;
#   TDA = arm D + shift augmentation;  TF = arm T's Transformer on NB's input (report only; slow front end, run last).
#   T0 is experiment 48's TB (runs/exp48/ManyRx), not rerun.
# All T-family arms: warm-up 200 steps as experiment 48's TB; shift augmentation as experiment 46 (p 0.5, |s| 3-20).
#   1. wait until no small_run*.py training is running;  2. self-check (stop if it fails);
#   3. smoke: TD, TDA, TF, 20 steps, fold 0 (stop if one fails);  4. folds 0-3 x TA, TD, TDA;  5. folds 0-3 x TF.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp50.sh >> logs/exp50.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp50.sh pilot/small_run4.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run" > /dev/null; do echo "== $(date) a small_run training is still running, waiting 2 min"; sleep 120; done
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp50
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
args() {   # $1 = TA | TD | TDA | TF  ->  ARGS, TAGP (tag without _r<round>_s2023)
  case $1 in
    TA)  ARGS="--arm T --shift_aug 0.5 --warmup 200"; TAGP=smallT_ManyRx_d64_saug ;;
    TD)  ARGS="--arm D --shift_aug 0 --warmup 200";   TAGP=smallD_ManyRx_d64_noaug ;;
    TDA) ARGS="--arm D --shift_aug 0.5 --warmup 200"; TAGP=smallD_ManyRx_d64_saug ;;
    TF)  ARGS="--arm F --shift_aug 0 --warmup 200";   TAGP=smallF_ManyRx_d64_noaug ;;
  esac
}
# ---------------------------------------------------------------- 2. self-check
ready; echo "== $(date) exp50 self-check"
$PYQ pilot/small_run4.py --code $IB --workdir $E/smoke --arm D --shift_aug 0 --round 0 --selfcheck_only || { echo "== FAIL exp50 self-check: stop"; exit 1; }
# ---------------------------------------------------------------- 3. smoke
for arm in TD TDA TF; do
  args $arm
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp50 smoke $arm"
    $PYQ pilot/small_run4.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp50 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp50 smoke ok"
# ---------------------------------------------------------------- 4 / 5. training
train() {   # $1 = arm, $2 = fold
  args $1; tag=${TAGP}_r$2_s2023
  if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $1 $tag"
  $PYQ pilot/small_run4.py --code $IB --workdir $E/ManyRx --dataset ManyRx $ARGS --round $2 --seed 2023 || echo "== FAIL $tag"
}
for r in 0 1 2 3; do for arm in TA TD TDA; do train $arm $r; done; done
echo "== $(date) EXP50_T_FAMILY_DONE"
for r in 0 1 2 3; do train TF $r; done
echo "== $(date) EXP50_DONE"
