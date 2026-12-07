#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 73, pre-registered in 千问实验记录.md: phase-only vs
# magnitude-only perturbation. small_run19.py (md5 0e27aee6 = small_run18.py + --shift_mode phs / mag), arm T, folds 0-3:
#   TPh20 (random smooth all-pass, |delta| 3-20), TMag6 and TMag3 (random smooth gain, RMS 6 / 3 dB);
#   ManyRx and ManySig, seeds 2023-2025. References T0 / TQ20 / TAc20 come from experiments 68-70.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp73 start"
md5sum pilot/q1204_03_exp73.sh pilot/small_run19.py
[ "$(md5sum pilot/small_run19.py | cut -c1-8)" = 0e27aee6 ] || { echo "== small_run19.py is not 0e27aee6: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp73
mkdir -p $E/smoke $E/ManySig $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
vargs() { case $1 in TPh20) echo "--arm T --shift_aug 0.5 --shift_mode phs --warmup 200";;
          TMag3) echo "--arm T --shift_aug 0.5 --shift_mode mag --mag_db 3 --warmup 200";;
          TMag6) echo "--arm T --shift_aug 0.5 --shift_mode mag --mag_db 6 --warmup 200";; esac; }
vtag() { case $1 in TPh20) echo saug_phs;; TMag3) echo saug_mag3;; TMag6) echo saug_mag6;; esac; }
for v in TPh20 TMag6 TMag3; do
  if [ ! -f $E/smoke/smallT_ManySig_d64_$(vtag $v)_r0_s2023.json ]; then
    ready; echo "== $(date) exp73 smoke $v (ManySig)"
    $PYQ pilot/small_run19.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp73 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp73 smoke ok"
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed
  tag=smallT_${1}_d64_$(vtag $2)_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run19.py --code $IB --workdir $E/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for v in TPh20 TMag6; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx $v $r $s; done; done; done
for v in TPh20 TMag6; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig $v $r $s; done; done; done
for d in ManyRx ManySig; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 $d TMag3 $r $s; done; done; done
echo "== $(date) EXP73_DONE"
