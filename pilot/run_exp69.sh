#!/bin/bash
# 2026-12-04 (user: "一直帮我找机制跑验证，直到有效为止"). Experiment 69, pre-registered in 千问实验记录.md: confirm the
# phase-reliance mechanism of experiment 68 on ManySig seed 2023 and ManyRx seeds 2024, 2025; small_run18.py unchanged;
# arms T0, TAc20 (circular |s| 3-20), TQ (centred zero-mean dispersion, |s| 3-20); folds 0-3; no fold-0 rule.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp69.sh >> logs/exp69.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp69.sh pilot/small_run18.py
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/run_exp6[0-8]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp69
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
vargs() { case $1 in T0) echo "--arm T --shift_aug 0 --warmup 200";; TAc20) echo "--arm T --shift_aug 0.5 --shift_mode circ --warmup 200";;
          TQ) echo "--arm T --shift_aug 0.5 --shift_mode quad --warmup 200";; esac; }
vtag() { case $1 in T0) echo noaug;; TAc20) echo saug_circ;; TQ) echo saug_quad;; esac; }
for v in T0 TAc20 TQ; do
  if [ ! -f $E/smoke/smallT_ManySig_d64_$(vtag $v)_r0_s2023.json ]; then
    ready; echo "== $(date) exp69 smoke $v (ManySig)"
    $PYQ pilot/small_run18.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp69 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp69 smoke ok"
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed
  tag=smallT_${1}_d64_$(vtag $2)_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run18.py --code $IB --workdir $E/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for r in 0 1 2 3; do for v in T0 TAc20 TQ; do run1 ManySig $v $r 2023; done; done
for s in 2024 2025; do for r in 0 1 2 3; do for v in T0 TAc20 TQ; do run1 ManyRx $v $r $s; done; done; done
echo "== $(date) EXP69_DONE"
