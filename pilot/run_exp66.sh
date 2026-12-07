#!/bin/bash
# 2026-12-04 (user: "登记检验实验", "写代码并排队", "lora还没上传完，你可以先跑"). Experiment 66, pre-registered in
# 千问实验记录.md (18:25): posterior-weighted orbit pooling; small_run16.py. Stage A: ManyRx, seed 2023, folds 0-3.
#   candidates (all arm O, S = {-20, ..., 20} step 5, no augmentation, --wd 1e-4 --label_smooth 0.1):
#     OPM  --orbit_weight mix;   OPMS --orbit_weight mix --orbit_loss sup;   OPW --orbit_weight feat --orbit_loss sup
#   1. smoke the three (20 steps);  2. fold 0 of each;  3. fold-0 rule per candidate (dropped if CR < 94.07 and
#   CRD < 92.42);  4. folds 1-3 of the kept ones. Stage B is started separately, after stage A is evaluated locally.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp66.sh >> logs/exp66.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp66.sh pilot/small_run16.py
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/run_exp6[0-5]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp66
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
BASE="--arm O --orbit_max 20 --orbit_step 5 --shift_aug 0 --warmup 200 --eval_bs 128 --wd 1e-4 --label_smooth 0.1"
cargs() { case $1 in OPM) echo "$BASE --orbit_weight mix";; OPMS) echo "$BASE --orbit_weight mix --orbit_loss sup";; OPW) echo "$BASE --orbit_weight feat --orbit_loss sup";; esac; }
ctag() { case $1 in OPM) echo smallO_ManyRx_d64_noaug_m20s5_wmix_reg;; OPMS) echo smallO_ManyRx_d64_noaug_m20s5_osup_wmix_reg;; OPW) echo smallO_ManyRx_d64_noaug_m20s5_osup_wfeat_reg;; esac; }
for v in OPM OPMS OPW; do
  if [ ! -f $E/smoke/$(ctag $v)_r0_s2023.json ]; then
    ready; echo "== $(date) exp66 smoke $v"
    $PYQ pilot/small_run16.py --code $IB --workdir $E/smoke --dataset ManyRx $(cargs $v) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp66 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp66 smoke ok"
run1() {  # $1 candidate, $2 fold
  tag=$(ctag $1)_r${2}_s2023
  if [ -f $E/ManyRx/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag ($1)"
  $PYQ pilot/small_run16.py --code $IB --workdir $E/ManyRx --dataset ManyRx $(cargs $1) --round $2 --seed 2023 || echo "== FAIL $tag"
}
KEEP=""
for v in OPM OPMS OPW; do
  run1 $v 0
  if $PYQ - "$E/ManyRx/$(ctag $v)_r0_s2023.json" $v << 'PY'
import json, sys
c = json.load(open(sys.argv[1]))["res"]["r0_s2023"]["cond"]
cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
drop = cr < 94.07 and crd < 92.42
print(f"== fold-0 rule {sys.argv[2]}: CR {cr:.2f}, CRD {crd:.2f} (dropped only if CR < 94.07 and CRD < 92.42) -> {'DROP' if drop else 'keep'}")
sys.exit(1 if drop else 0)
PY
  then KEEP="$KEEP $v"; fi
done
echo "== $(date) fold-0 rule: kept [$KEEP ]"
for v in $KEEP; do for r in 1 2 3; do run1 $v $r; done; done
echo "== $(date) EXP66_STAGE_A_DONE"
