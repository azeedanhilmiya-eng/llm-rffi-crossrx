#!/bin/bash
# 2026-12-04 (user: "为什么停止，你去接着跑", "难道就没有方法可以把简单的平移增强融入到网络吗"). Experiment 60,
# pre-registered in 千问实验记录.md (10:11): arm S = TinyB on a phase-referenced spectrum (--ref lin | sym | mag), no
# augmentation; diagnostics TAc / TAt (arm T, --shift_mode circ | trunc). small_run10.py. ManyRx, seed 2023.
#   stage A: smoke (lin, sym, mag, TAc, TAt) -> fold 0 of lin, sym, mag -> per-candidate fold-0 rule (a candidate with
#            CR < 93.42 and CRD < 91.22 is dropped; the others go on) -> folds 1-3 of the others -> TAc, TAt folds 0-3
#            -> gate60.py (X1 per candidate, S* = best X1 candidate); stage B only if some S* exists:
#   B1 ManySig S* folds 0-3 (seed 2023);  B2 ManyRx seeds 2024, 2025: TA and S* folds 0-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp60.sh >> logs/exp60.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp60.sh pilot/small_run10.py pilot/gate60.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp60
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
sargs() { echo "--arm S --ref $1 --shift_aug 0 --warmup 200"; }
TA="--arm T --shift_aug 0.5 --warmup 200"
run1() {  # $1 dataset, $2 workdir, $3 args, $4 tag prefix, $5 fold, $6 seed
  tag=${4}_r${5}_s${6}
  if [ -f $2/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag ($1)"
  $PYQ pilot/small_run10.py --code $IB --workdir $2 --dataset $1 $3 --round $5 --seed $6 || echo "== FAIL $tag"
}
smoke() {  # $1 args, $2 tag prefix
  if [ ! -f $E/smoke/${2}_r0_s2023.json ]; then
    ready; echo "== $(date) exp60 smoke $2"
    $PYQ pilot/small_run10.py --code $IB --workdir $E/smoke --dataset ManyRx $1 --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp60 smoke $2: stop"; exit 1; }
  fi
}
for ref in lin sym mag; do smoke "$(sargs $ref)" smallS_ManyRx_d64_noaug_$ref; done
smoke "$TA --shift_mode circ" smallT_ManyRx_d64_saug_circ
smoke "$TA --shift_mode trunc" smallT_ManyRx_d64_saug_trunc
echo "== $(date) exp60 smoke ok"
KEEP=""
for ref in lin sym mag; do
  run1 ManyRx $E/ManyRx "$(sargs $ref)" smallS_ManyRx_d64_noaug_$ref 0 2023
  if $PYQ - "$E/ManyRx/smallS_ManyRx_d64_noaug_${ref}_r0_s2023.json" $ref << 'PY'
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
for ref in $KEEP; do for r in 1 2 3; do run1 ManyRx $E/ManyRx "$(sargs $ref)" smallS_ManyRx_d64_noaug_$ref $r 2023; done; done
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$TA --shift_mode circ" smallT_ManyRx_d64_saug_circ $r 2023; done
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$TA --shift_mode trunc" smallT_ManyRx_d64_saug_trunc $r 2023; done
echo "== $(date) stage A done"
$PYQ pilot/gate60.py || { echo "== $(date) no candidate with X1: stage B not run (registered)"; echo "== $(date) EXP60_DONE (stage A only)"; exit 0; }
REF=$(cat $E/chosen.txt)
echo "== $(date) X1 holds, S* = $REF: stage B"
for r in 0 1 2 3; do run1 ManySig $E/ManySig "$(sargs $REF)" smallS_ManySig_d64_noaug_$REF $r 2023; done
for s in 2024 2025; do
  for r in 0 1 2 3; do
    run1 ManyRx $E/seeds "$TA" smallT_ManyRx_d64_saug $r $s
    run1 ManyRx $E/seeds "$(sargs $REF)" smallS_ManyRx_d64_noaug_$REF $r $s
  done
done
echo "== $(date) EXP60_DONE"
