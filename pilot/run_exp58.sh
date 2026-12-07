#!/bin/bash
# 2026-12-04 (user: "先写登记", "开始写代码"). Experiment 58, pre-registered in 千问实验记录.md (00:39, supplement 00:43):
# arm K = TinyK (learned timing canonicaliser + TinyB), small_run8.py. ManyRx, seed 2023.
#   TK = no augmentation (main); TKA = shift augmentation 0.5; TKF = TK with the fixed power score (--canon fixed).
#   T0 (experiment 48) and TA (experiment 50) are not rerun.
#   1. wait until no small_run / diag job is running;  2. smoke TK, TKA, TKF (fold 0, 20 steps; the start-up
#   self-checks of arm K run here);  3. TK fold 0;  4. registered fold-0 rule: TK fold-0 CR >= 94.89 and CRD >= 93.16
#   (midpoints of T0 and TA), otherwise stop;  5. TK folds 1-3;  6. TKA folds 0-3;  7. TKF folds 0-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp58.sh >> logs/exp58.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp58.sh pilot/small_run8.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/diag5|pilot/cfo53.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp58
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
args() {   # $1 = TK | TKA | TKF -> ARGS, TAGP
  case $1 in
    TK)  ARGS="--arm K --shift_aug 0 --warmup 200";                TAGP=smallK_ManyRx_d64_noaug ;;
    TKA) ARGS="--arm K --shift_aug 0.5 --warmup 200";              TAGP=smallK_ManyRx_d64_saug ;;
    TKF) ARGS="--arm K --shift_aug 0 --warmup 200 --canon fixed";  TAGP=smallK_ManyRx_d64_noaug_cf ;;
  esac
}
train() {  # $1 arm, $2 fold
  args $1; tag=${TAGP}_r$2_s2023
  if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) train $1 $tag"
  $PYQ pilot/small_run8.py --code $IB --workdir $E/ManyRx --dataset ManyRx $ARGS --round $2 --seed 2023 || echo "== FAIL $tag"
}
for arm in TK TKA TKF; do
  args $arm
  if [ ! -f $E/smoke/${TAGP}_r0_s2023.json ]; then
    ready; echo "== $(date) exp58 smoke $arm"
    $PYQ pilot/small_run8.py --code $IB --workdir $E/smoke --dataset ManyRx $ARGS --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp58 smoke $arm: stop"; exit 1; }
  fi
done
echo "== $(date) exp58 smoke ok"
train TK 0
$PYQ - "$E/ManyRx/smallK_ManyRx_d64_noaug_r0_s2023.json" << 'PY' || { echo "== $(date) FOLD0_RULE_FAILED: stop (registered fold-0 rule)"; exit 0; }
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
ok = cr >= 94.89 and crd >= 93.16
print(f"== fold-0 rule: TK CR {cr:.2f} (need >= 94.89), CRD {crd:.2f} (need >= 93.16) -> {'pass' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
echo "== $(date) fold-0 rule passed"
for r in 1 2 3; do train TK $r; done
for r in 0 1 2 3; do train TKA $r; done
for r in 0 1 2 3; do train TKF $r; done
echo "== $(date) EXP58_DONE"
