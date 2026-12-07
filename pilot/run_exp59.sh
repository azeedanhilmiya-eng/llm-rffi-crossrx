#!/bin/bash
# 2026-12-04 (user: "继续跑你说的，你把训练任务安排好9个小时之后我再来看"). Experiment 59, pre-registered in
# 千问实验记录.md (01:16): TKP = TinyK with the fixed lag-20 autocorrelation timing metric (--canon acorr), small_run9.py.
#   stage A (ManyRx, seed 2023): smoke TKP, TKPA -> TKP fold 0 -> fold-0 rule (CR >= 94.89, CRD >= 93.16) -> TKP folds 1-3
#           -> TKPA folds 0-3 -> gate59.py (X1); stage B runs only if X1 holds:
#   B1 ManySig TKP folds 0-3 (seed 2023);  B2 ManyRx seeds 2024, 2025: TA and TKP folds 0-3;  B3 TA seed 2023 fold 0 again
#   with small_run9.py (reproducibility, report only).
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp59.sh >> logs/exp59.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp59.sh pilot/small_run9.py pilot/gate59.py pilot/diag_fan_errors.py pilot/resync_eval.py pilot/fresh_data2.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp59
mkdir -p $E/smoke $E/ManyRx $E/ManySig $E/seeds $E/repro
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
TKP="--arm K --canon acorr --shift_aug 0 --warmup 200"
TKPA="--arm K --canon acorr --shift_aug 0.5 --warmup 200"
TA="--arm T --shift_aug 0.5 --warmup 200"
run1() {  # $1 dataset, $2 workdir, $3 args, $4 tag prefix, $5 fold, $6 seed
  tag=${4}_r${5}_s${6}
  if [ -f $2/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $tag ($1)"
  $PYQ pilot/small_run9.py --code $IB --workdir $2 --dataset $1 $3 --round $5 --seed $6 || echo "== FAIL $tag"
}
for arm in TKP TKPA; do
  if [ $arm = TKP ]; then ARGS=$TKP; TAGP=smallK_ManyRx_d64_noaug_ac; else ARGS=$TKPA; TAGP=smallK_ManyRx_d64_saug_ac; fi
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp59 smoke $arm"
    $PYQ pilot/small_run9.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp59 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp59 smoke ok"
run1 ManyRx $E/ManyRx "$TKP" smallK_ManyRx_d64_noaug_ac 0 2023
$PYQ - "$E/ManyRx/smallK_ManyRx_d64_noaug_ac_r0_s2023.json" << 'PY' || { echo "== $(date) FOLD0_RULE_FAILED: stop (registered fold-0 rule)"; exit 0; }
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
ok = cr >= 94.89 and crd >= 93.16
print(f"== fold-0 rule: TKP CR {cr:.2f} (need >= 94.89), CRD {crd:.2f} (need >= 93.16) -> {'pass' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
echo "== $(date) fold-0 rule passed"
for r in 1 2 3; do run1 ManyRx $E/ManyRx "$TKP" smallK_ManyRx_d64_noaug_ac $r 2023; done
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$TKPA" smallK_ManyRx_d64_saug_ac $r 2023; done
$PYQ pilot/gate59.py || { echo "== $(date) X1 does not hold: stage B not run (registered)"; echo "== $(date) EXP59_DONE (stage A only)"; exit 0; }
echo "== $(date) X1 holds: stage B"
for r in 0 1 2 3; do run1 ManySig $E/ManySig "$TKP" smallK_ManySig_d64_noaug_ac $r 2023; done
for s in 2024 2025; do
  for r in 0 1 2 3; do
    run1 ManyRx $E/seeds "$TA" smallT_ManyRx_d64_saug $r $s
    run1 ManyRx $E/seeds "$TKP" smallK_ManyRx_d64_noaug_ac $r $s
  done
done
run1 ManyRx $E/repro "$TA" smallT_ManyRx_d64_saug 0 2023
echo "== $(date) EXP59_DONE"
