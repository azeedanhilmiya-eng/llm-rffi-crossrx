#!/bin/bash
# 2026-12-04 (user: "Register and run 64"). Experiment 64, pre-registered in 千问实验记录.md (14:59): confirm that OPSR beats
# TAR on hard windows (weak + no L-STF); small_run15.py unchanged, the same TAR / OPSR arguments as experiment 63.
#   settings: ManySig seed 2023; ManyRx seeds 2024, 2025; folds 0-3; TAR and OPSR.
#   1. smoke TAR and OPSR on ManySig fold 0 (20 steps);  2. fold 0 of the three settings, both arms;
#   3. fold-0 rule: stop if in any setting OPSR's fold-0 CR and CRD are both more than 2.0 below TAR's;  4. folds 1-3.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp64.sh >> logs/exp64.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp64.sh pilot/small_run15.py
while pgrep -f "pilot/small_run|pilot/run_exp6[0-3]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp64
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
TAR="--arm T --shift_aug 0.5 --warmup 200 --wd 1e-4 --label_smooth 0.1"
OPSR="--arm O --orbit_max 20 --orbit_step 5 --shift_aug 0 --warmup 200 --eval_bs 128 --orbit_loss sup --wd 1e-4 --label_smooth 0.1"
run1() {  # $1 dataset, $2 arm (TAR | OPSR), $3 fold, $4 seed
  if [ $2 = TAR ]; then A=$TAR; T=smallT_${1}_d64_saug_reg; else A=$OPSR; T=smallO_${1}_d64_noaug_m20s5_osup_reg; fi
  tag=${T}_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run15.py --code $IB --workdir $E/$1 --dataset $1 $A --round $3 --seed $4 || echo "== FAIL $tag"
}
for v in TAR OPSR; do
  if [ $v = TAR ]; then A=$TAR; T=smallT_ManySig_d64_saug_reg; else A=$OPSR; T=smallO_ManySig_d64_noaug_m20s5_osup_reg; fi
  if [ ! -f $E/smoke/${T}_r0_s2023.json ]; then
    ready; echo "== $(date) exp64 smoke $v (ManySig)"
    $PYQ pilot/small_run15.py --code $IB --workdir $E/smoke --dataset ManySig $A --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp64 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp64 smoke ok"
SETTINGS="ManySig:2023 ManyRx:2024 ManyRx:2025"
for s in $SETTINGS; do for v in TAR OPSR; do run1 ${s%%:*} $v 0 ${s##*:}; done; done
for s in $SETTINGS; do
  ds=${s%%:*}; sd=${s##*:}
  $PYQ - "$E/$ds/smallT_${ds}_d64_saug_reg_r0_s${sd}.json" "$E/$ds/smallO_${ds}_d64_noaug_m20s5_osup_reg_r0_s${sd}.json" "$ds seed $sd" << 'PY' || { echo "== $(date) fold-0 rule: stop (registered; criteria not evaluated)"; echo "== $(date) EXP64_STOPPED"; exit 0; }
import json, sys
def acc(p, r="r0"):
    J = json.load(open(p)); k = [x for x in J["res"] if x.startswith(r + "_")][0]; c = J["res"][k]["cond"]
    return c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
(t1, t2), (o1, o2) = acc(sys.argv[1]), acc(sys.argv[2])
stop = (o1 < t1 - 2.0) and (o2 < t2 - 2.0)
print(f"== fold-0 rule {sys.argv[3]}: TAR CR {t1:.2f} CRD {t2:.2f} | OPSR CR {o1:.2f} CRD {o2:.2f} -> {'STOP' if stop else 'continue'}")
sys.exit(1 if stop else 0)
PY
done
echo "== $(date) fold-0 rule passed in all three settings"
for s in $SETTINGS; do for r in 1 2 3; do for v in TAR OPSR; do run1 ${s%%:*} $v $r ${s##*:}; done; done; done
echo "== $(date) EXP64_DONE"
