#!/bin/bash
# 2026-12-04 (user: "登记并做实验"). Experiment 67, pre-registered in 千问实验记录.md (19:47): synthetic acquisition offsets on
# Shen's LoRa data; lora_run2.py; arms T0R-L and OPSR-L (--wd 1e-4 --label_smooth 0.1); seeds 0, 1.
#   A1: training packets aligned, test levels 0 | 8,80 | 80,320 | 320,640.   A2: training packets shifted 80,320; test 0 | 80,320.
#   1. self-check only;  2. smoke (T0 and O of A1, T0 of A2);  3. A1 seed 0;  4. code guard: stop if T0R-L's A1 seed-0
#   unseen mean at level 0 is below 80;  5. A1 seed 1;  6. A2 seeds 0, 1.
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp67.sh >> logs/exp67.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp67.sh pilot/lora_run2.py
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/run_exp6[0-6]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; D=$R/data/lora_spec; E=$R/runs/exp67
mkdir -p $E/smoke $E/A1 $E/A2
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
L4="0|8,80|80,320|320,640"
ready
$PYQ pilot/lora_run2.py --arm O --seed 0 --data $D --out $E/smoke $REG --test_levels "$L4" --selfcheck_only || { echo "== FAIL exp67 self-check: stop"; exit 1; }
for v in T0 O; do
  if [ ! -f $E/smoke/lora_${v}R_hetero_s0_smoke.json ]; then
    ready; echo "== $(date) exp67 smoke A1 $v"
    $PYQ pilot/lora_run2.py --arm $v --seed 0 --data $D --out $E/smoke $REG --test_levels "$L4" --max_steps 20 || { echo "== FAIL exp67 smoke A1 $v: stop"; exit 1; }
  fi
done
if [ ! -f $E/smoke/lora_T0R_hetero_tr80-320_s0_smoke.json ]; then
  ready; echo "== $(date) exp67 smoke A2 T0"
  $PYQ pilot/lora_run2.py --arm T0 --seed 0 --data $D --out $E/smoke $REG --train_off 80,320 --test_levels "0|80,320" --max_steps 20 || { echo "== FAIL exp67 smoke A2: stop"; exit 1; }
fi
echo "== $(date) exp67 smoke ok"
run1() {  # $1 arm, $2 seed, $3 condition A1 | A2
  if [ $3 = A1 ]; then X="--test_levels $L4"; T=lora_${1}R_hetero_s${2}; else X="--train_off 80,320 --test_levels 0|80,320"; T=lora_${1}R_hetero_tr80-320_s${2}; fi
  if [ -f $E/$3/$T.json ]; then echo "== skip $3 $T (done)"; return; fi
  ready; echo "== $(date) run $3 $1 seed $2"
  $PYQ pilot/lora_run2.py --arm $1 --seed $2 --data $D --out $E/$3 $REG $X || echo "== FAIL $3 $1 seed $2"
}
for v in T0 O; do run1 $v 0 A1; done
$PYQ - $E/A1/lora_T0R_hetero_s0.json << 'PY' || { echo "== $(date) code guard: stop (criteria not evaluated)"; echo "== $(date) EXP67_STOPPED"; exit 0; }
import json, sys
J = json.load(open(sys.argv[1]))
u = [v["acc"] for v in J["acc_levels"]["0,0"].values() if not v["train"]]
m = sum(u) / len(u)
print(f"== code guard: T0R-L A1 seed 0 level 0 unseen mean {m:.2f} (experiment 65: 86.65; stop if < 80) -> {'STOP' if m < 80 else 'continue'}")
sys.exit(1 if m < 80 else 0)
PY
for v in T0 O; do run1 $v 1 A1; done
for s in 0 1; do for v in T0 O; do run1 $v $s A2; done; done
echo "== $(date) EXP67_DONE"
