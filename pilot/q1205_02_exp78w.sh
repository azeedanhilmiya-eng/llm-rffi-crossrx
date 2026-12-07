#!/bin/bash
# 2026-12-05 (user: "数据定强度的方法"). Experiment 78, WiSig part, pre-registered in 千问实验记录.md: the strength of the random
# smooth all-pass (TPh) is chosen on held-out training receivers. small_run21.py (md5 01dc9b8e = small_run20.py + --inner).
#   strengths 0 (T0), 5 ([1, 5]), 10 ([1, 10]), 20 ([3, 20]), 40 ([6, 40]), 80 ([12, 80]); arm T, folds 0-3, seeds 2023-2025.
#   inner: --inner 0/3 (first third of the training receivers held out), 6 strengths -> runs/exp78w/inner/<dataset>;
#   full curve: TPh 5 / 10 / 40 / 80 on all training receivers -> runs/exp78w/full/<dataset> (T0, TPh20 exist).
#   Order: ManySig inner, ManySig full, ManyRx inner, ManyRx full.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp78w start"
md5sum pilot/q1205_02_exp78w.sh pilot/small_run21.py
[ "$(md5sum pilot/small_run21.py | cut -c1-8)" = 01dc9b8e ] || { echo "== small_run21.py is not 01dc9b8e: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp78w
mkdir -p $E/smoke $E/inner/ManyRx $E/inner/ManySig $E/full/ManyRx $E/full/ManySig
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
P="--arm T --shift_aug 0.5 --shift_mode phs --warmup 200"
vargs() { case $1 in 0) echo "--arm T --shift_aug 0 --warmup 200";; 5) echo "$P --shift_min 1 --shift_max 5";; 10) echo "$P --shift_min 1 --shift_max 10";;
          20) echo "$P";; 40) echo "$P --shift_min 6 --shift_max 40";; 80) echo "$P --shift_min 12 --shift_max 80";; esac; }
vtag() { case $1 in 0) echo noaug;; 5) echo saug_phs_sr1-5;; 10) echo saug_phs_sr1-10;; 20) echo saug_phs;; 40) echo saug_phs_sr6-40;; 80) echo saug_phs_sr12-80;; esac; }
if [ ! -f $E/smoke/smallT_ManySig_d64_$(vtag 5)_in0of3_r0_s2023.json ]; then
  ready; echo "== $(date) exp78w smoke (ManySig, inner 0/3)"
  $PYQ pilot/small_run21.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs 5) --inner 0/3 --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp78w smoke: stop"; exit 1; }
fi
echo "== $(date) exp78w smoke ok"
runi() {  # $1 dataset, $2 strength, $3 fold, $4 seed
  tag=smallT_${1}_d64_$(vtag $2)_in0of3_r${3}_s${4}
  if [ -f $E/inner/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run21.py --code $IB --workdir $E/inner/$1 --dataset $1 $(vargs $2) --inner 0/3 --round $3 --seed $4 || echo "== FAIL $tag"
}
runf() {  # $1 dataset, $2 strength, $3 fold, $4 seed
  tag=smallT_${1}_d64_$(vtag $2)_r${3}_s${4}
  if [ -f $E/full/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run21.py --code $IB --workdir $E/full/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for ds in ManySig ManyRx; do
  for s in 2023 2024 2025; do for r in 0 1 2 3; do for d in 0 5 10 20 40 80; do runi $ds $d $r $s; done; done; done
  echo "== $(date) EXP78W_INNER_DONE $ds"
  for s in 2023 2024 2025; do for r in 0 1 2 3; do for d in 5 10 40 80; do runf $ds $d $r $s; done; done; done
  echo "== $(date) EXP78W_FULL_DONE $ds"
done
echo "== $(date) EXP78W_DONE"
