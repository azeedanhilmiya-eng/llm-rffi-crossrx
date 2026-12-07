#!/bin/bash
# 2026-12-04 (user: "你去接着跑", "启动吧"). Experiment 61, pre-registered in 千问实验记录.md (10:47): arm O = orbit
# pooling over circular shifts S = {-20..20} (OP41, --orbit_step 1) and {-20, -15, ..., 20} (OP9, --orbit_step 5),
# no augmentation; small_run13.py (GPU if available, else CPU). ManyRx, seed 2023.
#   stage A: smoke OP41, OP9 -> fold 0 of both -> per-candidate fold-0 rule (dropped if CR < 93.42 and CRD < 91.22)
#            -> folds 1-3 of the others -> gate61.py (X1 per candidate, S* = best X1 candidate); stage B only if S* exists:
#   B1 ManySig S* folds 0-3 (seed 2023);  B2 ManyRx seeds 2024, 2025: TA and S* folds 0-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp61.sh >> logs/exp61.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp61.sh pilot/small_run13.py pilot/gate61.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp61
mkdir -p $E/smoke $E/ManyRx $E/ManySig $E/seeds
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
oargs() { echo "--arm O --orbit_max 20 --orbit_step ${1#m20s} --shift_aug 0 --warmup 200 --eval_bs 128"; }
TA="--arm T --shift_aug 0.5 --warmup 200"
run1() {  # $1 dataset, $2 workdir, $3 args, $4 tag prefix, $5 fold, $6 seed
  tag=${4}_r${5}_s${6}
  if [ -f $2/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag ($1)"
  $PYQ pilot/small_run13.py --code $IB --workdir $2 --dataset $1 $3 --round $5 --seed $6 || echo "== FAIL $tag"
}
smoke() {  # $1 args, $2 tag prefix
  if [ ! -f $E/smoke/${2}_r0_s2023.json ]; then
    ready; echo "== $(date) exp61 smoke $2"
    $PYQ pilot/small_run13.py --code $IB --workdir $E/smoke --dataset ManyRx $1 --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp61 smoke $2: stop"; exit 1; }
  fi
}
for ref in m20s1 m20s5; do smoke "$(oargs $ref)" smallO_ManyRx_d64_noaug_$ref; done
echo "== $(date) exp61 smoke ok"
KEEP=""
for ref in m20s1 m20s5; do
  run1 ManyRx $E/ManyRx "$(oargs $ref)" smallO_ManyRx_d64_noaug_$ref 0 2023
  if $PYQ - "$E/ManyRx/smallO_ManyRx_d64_noaug_${ref}_r0_s2023.json" $ref << 'PY'
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
drop = cr < 93.42 and crd < 91.22
print(f"== fold-0 rule {sys.argv[2]}: CR {cr:.2f}, CRD {crd:.2f} (dropped only if CR < 93.42 and CRD < 91.22) -> {'DROP' if drop else 'keep'}")
sys.exit(1 if drop else 0)
PY
  then KEEP="$KEEP $ref"; fi
done
echo "== $(date) fold-0 rule: kept [$KEEP ]"
for ref in $KEEP; do for r in 1 2 3; do run1 ManyRx $E/ManyRx "$(oargs $ref)" smallO_ManyRx_d64_noaug_$ref $r 2023; done; done
echo "== $(date) stage A done"
$PYQ pilot/gate61.py || { echo "== $(date) no candidate with X1: stage B not run (registered)"; echo "== $(date) EXP61_DONE (stage A only)"; exit 0; }
REF=$(cat $E/chosen.txt)
echo "== $(date) X1 holds, S* = $REF: stage B"
for r in 0 1 2 3; do run1 ManySig $E/ManySig "$(oargs $REF)" smallO_ManySig_d64_noaug_$REF $r 2023; done
for s in 2024 2025; do
  for r in 0 1 2 3; do
    run1 ManyRx $E/seeds "$TA" smallT_ManyRx_d64_saug $r $s
    run1 ManyRx $E/seeds "$(oargs $REF)" smallO_ManyRx_d64_noaug_$REF $r $s
  done
done
echo "== $(date) EXP61_DONE"
