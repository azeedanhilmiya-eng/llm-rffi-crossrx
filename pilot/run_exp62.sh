#!/bin/bash
# 2026-12-04 (user: "那怎么增强正则", "登记并排队"). Experiment 62, pre-registered in 千问实验记录.md (11:07): regularisers
# inside arm O (OP9 base: orbit pooling over S = {-20, -15, ..., 20}), no data augmentation; small_run14.py.
#   candidates: OPS (--orbit_loss sup), OPC (--orbit_loss cons), OPD (--orbit_drop 3); diagnostic OPR (--wd 1e-4 --label_smooth 0.1).
#   0. wait until run_exp61.sh has finished;  1. smoke the four;  2. fold 0 of OPS, OPC, OPD -> per-candidate fold-0 rule
#   (dropped if CR < 93.42 and CRD < 91.22) -> folds 1-3 of the others;  3. OPR folds 0-3;  4. gate62.py (X1; S*);
#   stage B only if S* exists: ManySig S* folds 0-3; ManyRx seeds 2024, 2025: TA and S* folds 0-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp62.sh >> logs/exp62.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start (queued behind run_exp61.sh)"
md5sum pilot/run_exp62.sh pilot/small_run14.py pilot/gate62.py pilot/diag_fan_errors.py
while pgrep -f "pilot/run_exp61.sh" > /dev/null; do sleep 120; done
echo "== $(date) run_exp61.sh has finished"
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp62
mkdir -p $E/smoke $E/ManyRx $E/ManySig $E/seeds
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
BASE="--arm O --orbit_max 20 --orbit_step 5 --shift_aug 0 --warmup 200 --eval_bs 128"
vargs() {   # $1 = osup | ocons | d3 | reg
  case $1 in
    osup)  echo "$BASE --orbit_loss sup" ;;
    ocons) echo "$BASE --orbit_loss cons" ;;
    d3)    echo "$BASE --orbit_drop 3" ;;
    reg)   echo "$BASE --wd 1e-4 --label_smooth 0.1" ;;
  esac
}
TA="--arm T --shift_aug 0.5 --warmup 200"
run1() {  # $1 dataset, $2 workdir, $3 args, $4 tag prefix, $5 fold, $6 seed
  tag=${4}_r${5}_s${6}
  if [ -f $2/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag ($1)"
  $PYQ pilot/small_run14.py --code $IB --workdir $2 --dataset $1 $3 --round $5 --seed $6 || echo "== FAIL $tag"
}
for v in osup ocons d3 reg; do
  tg=smallO_ManyRx_d64_noaug_m20s5_$v
  if [ ! -f $E/smoke/${tg}_r0_s2023.json ]; then
    ready; echo "== $(date) exp62 smoke $v"
    $PYQ pilot/small_run14.py --code $IB --workdir $E/smoke --dataset ManyRx $(vargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp62 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp62 smoke ok"
KEEP=""
for v in osup ocons d3; do
  run1 ManyRx $E/ManyRx "$(vargs $v)" smallO_ManyRx_d64_noaug_m20s5_$v 0 2023
  if $PYQ - "$E/ManyRx/smallO_ManyRx_d64_noaug_m20s5_${v}_r0_s2023.json" $v << 'PY'
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
drop = cr < 93.42 and crd < 91.22
print(f"== fold-0 rule {sys.argv[2]}: CR {cr:.2f}, CRD {crd:.2f} (dropped only if CR < 93.42 and CRD < 91.22) -> {'DROP' if drop else 'keep'}")
sys.exit(1 if drop else 0)
PY
  then KEEP="$KEEP $v"; fi
done
echo "== $(date) fold-0 rule: kept [$KEEP ]"
for v in $KEEP; do for r in 1 2 3; do run1 ManyRx $E/ManyRx "$(vargs $v)" smallO_ManyRx_d64_noaug_m20s5_$v $r 2023; done; done
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$(vargs reg)" smallO_ManyRx_d64_noaug_m20s5_reg $r 2023; done
echo "== $(date) stage A done"
$PYQ pilot/gate62.py || { echo "== $(date) no candidate with X1: stage B not run (registered)"; echo "== $(date) EXP62_DONE (stage A only)"; exit 0; }
V=$(cat $E/chosen.txt)
echo "== $(date) X1 holds, S* = $V: stage B"
for r in 0 1 2 3; do run1 ManySig $E/ManySig "$(vargs $V)" smallO_ManySig_d64_noaug_m20s5_$V $r 2023; done
for s in 2024 2025; do
  for r in 0 1 2 3; do
    run1 ManyRx $E/seeds "$TA" smallT_ManyRx_d64_saug $r $s
    run1 ManyRx $E/seeds "$(vargs $V)" smallO_ManyRx_d64_noaug_m20s5_$V $r $s
  done
done
echo "== $(date) EXP62_DONE"
