#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 70, pre-registered in 千问实验记录.md: dose-response
# of the centred dispersion perturbation. small_run18.py unchanged (md5 59bada87), arm T, folds 0-3.
#   ManyRx seeds 2023-2025 and ManySig seeds 2023-2025: TQ10 (|delta| 1-10), TQ40 (6-40), TQ80 (12-80);
#   ManySig seeds 2024, 2025 also T0, TAc20, TQ20 (the other settings have them from experiments 68 and 69).
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp70 start"
md5sum pilot/q1204_01_exp70.sh pilot/small_run18.py
[ "$(md5sum pilot/small_run18.py | cut -c1-8)" = 59bada87 ] || { echo "== small_run18.py is not 59bada87: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp70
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
Q="--arm T --shift_aug 0.5 --shift_mode quad --warmup 200"
vargs() { case $1 in T0) echo "--arm T --shift_aug 0 --warmup 200";; TAc20) echo "--arm T --shift_aug 0.5 --shift_mode circ --warmup 200";;
          TQ20) echo "$Q";; TQ10) echo "$Q --shift_min 1 --shift_max 10";; TQ40) echo "$Q --shift_min 6 --shift_max 40";;
          TQ80) echo "$Q --shift_min 12 --shift_max 80";; esac; }
vtag() { case $1 in T0) echo noaug;; TAc20) echo saug_circ;; TQ20) echo saug_quad;; TQ10) echo saug_quad_sr1-10;;
          TQ40) echo saug_quad_sr6-40;; TQ80) echo saug_quad_sr12-80;; esac; }
for v in TQ10 TQ40 TQ80; do
  if [ ! -f $E/smoke/smallT_ManySig_d64_$(vtag $v)_r0_s2023.json ]; then
    ready; echo "== $(date) exp70 smoke $v (ManySig)"
    $PYQ pilot/small_run18.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp70 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp70 smoke ok"
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed
  tag=smallT_${1}_d64_$(vtag $2)_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run18.py --code $IB --workdir $E/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx TQ40 $r $s; done; done
for s in 2024 2025; do for r in 0 1 2 3; do for v in T0 TAc20 TQ20; do run1 ManySig $v $r $s; done; done; done
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig TQ40 $r $s; done; done
for v in TQ80 TQ10; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx $v $r $s; done; done; done
for v in TQ80 TQ10; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig $v $r $s; done; done; done
echo "== $(date) EXP70_DONE"
