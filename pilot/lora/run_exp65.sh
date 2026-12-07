#!/bin/bash
# 2026-12-04 (user: "去lora上测一下"). Experiment 65, pre-registered in 千问实验记录.md: OPS on Shen's LoRa dataset,
# heterogeneous protocol; lora_run.py; arms TAR-L, OPSR-L, T0R-L (all --wd 1e-4 --label_smooth 0.1); seeds 0, 1.
#   1. self-check only (no training);  2. smoke 20 steps per arm;  3. seed 0: TA, O, T0;
#   4. seed-0 rule: stop if OPSR-L's unseen mean is more than 3.0 below TAR-L's and more than 3.0 below 93.01 (Shen, seed 0);
#   5. seed 1: TA, O, T0.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp65.sh >> logs/exp65.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp65.sh pilot/lora_run.py
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/run_exp6[0-4]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; D=$R/data/lora_spec; E=$R/runs/exp65
mkdir -p $E/smoke $E/hetero
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
REG="--wd 1e-4 --label_smooth 0.1"
ready
$PYQ pilot/lora_run.py --arm O --seed 0 --data $D --out $E/smoke $REG --selfcheck_only || { echo "== FAIL exp65 self-check: stop"; exit 1; }
for v in TA O T0; do
  if [ ! -f $E/smoke/lora_${v}R_hetero_s0_smoke.json ]; then
    ready; echo "== $(date) exp65 smoke $v"
    $PYQ pilot/lora_run.py --arm $v --seed 0 --data $D --out $E/smoke $REG --max_steps 20 || { echo "== FAIL exp65 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp65 smoke ok"
run1() {  # $1 arm, $2 seed
  if [ -f $E/hetero/lora_${1}R_hetero_s${2}.json ]; then echo "== skip $1 seed $2 (done)"; return; fi
  ready; echo "== $(date) run $1 seed $2"
  $PYQ pilot/lora_run.py --arm $1 --seed $2 --data $D --out $E/hetero $REG || echo "== FAIL $1 seed $2"
}
for v in TA O T0; do run1 $v 0; done
$PYQ - $E/hetero/lora_TAR_hetero_s0.json $E/hetero/lora_OR_hetero_s0.json << 'PY' || { echo "== $(date) seed-0 rule: stop (registered; criteria not evaluated)"; echo "== $(date) EXP65_STOPPED"; exit 0; }
import json, sys
t, o = (json.load(open(p))["unseen_mean"] for p in sys.argv[1:3])
stop = (o < t - 3.0) and (o < 93.01 - 3.0)
print(f"== seed-0 rule: TAR-L {t:.2f} | OPSR-L {o:.2f} | Shen seed 0 93.01 -> {'STOP' if stop else 'continue'}")
sys.exit(1 if stop else 0)
PY
for v in TA O T0; do run1 $v 1; done
echo "== $(date) EXP65_DONE"
