#!/bin/bash
# 2026-12-04 (user: "一直帮我找机制跑验证，直到有效为止"). Experiment 68, pre-registered in 千问实验记录.md: which property of
# shift-trained models improves the hard windows? small_run17.py, arm T, ManyRx, seed 2023, folds 0-3.
#   T0 (no augmentation), TAc20 (circular |s| 3-20), TAcW (circular |s| 3-128), TQ (zero-mean dispersion, |s| 3-20).
#   1. smoke the four (20 steps);  2. fold 0 of each;  3. fold-0 rule (drop if CR < 88.4 and CRD < 86.2);  4. folds 1-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# run_exp68b.sh = run_exp68.sh with small_run18.py (dispersion centred on the spectral centroid; amended before any training).
# usage (in R):  nohup bash pilot/run_exp68b.sh >> logs/exp68.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp68b.sh pilot/small_run18.py
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/run_exp6[0-7]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp68
mkdir -p $E/smoke $E/ManyRx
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
          TAcW) echo "--arm T --shift_aug 0.5 --shift_mode circ --shift_min 3 --shift_max 128 --warmup 200";; TQ) echo "--arm T --shift_aug 0.5 --shift_mode quad --warmup 200";; esac; }
vtag() { case $1 in T0) echo smallT_ManyRx_d64_noaug;; TAc20) echo smallT_ManyRx_d64_saug_circ;; TAcW) echo smallT_ManyRx_d64_saug_circ_sr3-128;; TQ) echo smallT_ManyRx_d64_saug_quad;; esac; }
for v in T0 TAc20 TAcW TQ; do
  if [ ! -f $E/smoke/$(vtag $v)_r0_s2023.json ]; then
    ready; echo "== $(date) exp68 smoke $v"
    $PYQ pilot/small_run18.py --code $IB --workdir $E/smoke --dataset ManyRx $(vargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp68 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp68 smoke ok"
run1() {  # $1 arm, $2 fold
  tag=$(vtag $1)_r${2}_s2023
  if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag ($1)"
  $PYQ pilot/small_run18.py --code $IB --workdir $E/ManyRx --dataset ManyRx $(vargs $1) --round $2 --seed 2023 || echo "== FAIL $tag"
}
KEEP=""
for v in T0 TAc20 TAcW TQ; do
  run1 $v 0
  if $PYQ - "$E/ManyRx/$(vtag $v)_r0_s2023.json" $v << 'PY'
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
drop = cr < 88.4 and crd < 86.2
print(f"== fold-0 rule {sys.argv[2]}: CR {cr:.2f}, CRD {crd:.2f} (dropped only if CR < 88.4 and CRD < 86.2) -> {'DROP' if drop else 'keep'}")
sys.exit(1 if drop else 0)
PY
  then KEEP="$KEEP $v"; fi
done
echo "== $(date) fold-0 rule: kept [$KEEP ]"
for v in $KEEP; do for r in 1 2 3; do run1 $v $r; done; done
echo "== $(date) EXP68_DONE"
