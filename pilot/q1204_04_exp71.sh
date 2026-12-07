#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 71, pre-registered in 千问实验记录.md: phase-only and
# magnitude-only perturbations on Shen's LoRa data. lora_run3.py (md5 e86ff80b = lora_run2.py + arms TQ / TPh / TMag);
# arms T0, TQ20 (|s| 3-20), TQ40 (6-40), TPh20 (3-20), TMag6 (6 dB), all --wd 1e-4 --label_smooth 0.1; seeds 0-5.
#   1. self-checks (--selfcheck_only) of TQ, TPh, TMag;  2. smoke (20 steps);  3. seed 0;  4. code guard: stop if T0's seed-0
#   unseen mean is below 80 (experiment 65: 86.65);  5. seeds 1-5.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) exp71 start"
md5sum pilot/q1204_04_exp71.sh pilot/lora_run3.py
[ "$(md5sum pilot/lora_run3.py | cut -c1-8)" = e86ff80b ] || { echo "== lora_run3.py is not e86ff80b: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; D=$R/data/lora_spec; E=$R/runs/exp71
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
vargs() { case $1 in T0) echo "--arm T0";; TQ20) echo "--arm TQ --pmin 3 --pmax 20";; TQ40) echo "--arm TQ --pmin 6 --pmax 40";;
          TPh20) echo "--arm TPh --pmin 3 --pmax 20";; TMag6) echo "--arm TMag --mag_db 6";; esac; }
vtag() { case $1 in T0) echo lora_T0R;; TQ20) echo lora_TQ20R;; TQ40) echo lora_TQ40R;; TPh20) echo lora_TPh20R;; TMag6) echo lora_TMag6R;; esac; }
for v in TQ20 TPh20 TMag6; do
  ready; echo "== $(date) exp71 self-check $v"
  $PYQ pilot/lora_run3.py $(vargs $v) --seed 0 --data $D --out $E/smoke $REG --selfcheck_only || { echo "== FAIL exp71 self-check $v: stop"; exit 1; }
done
for v in T0 TQ20 TPh20 TMag6; do
  if [ ! -f $E/smoke/$(vtag $v)_hetero_s0_smoke.json ]; then
    ready; echo "== $(date) exp71 smoke $v"
    $PYQ pilot/lora_run3.py $(vargs $v) --seed 0 --data $D --out $E/smoke $REG --max_steps 20 || { echo "== FAIL exp71 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp71 smoke ok"
run1() {  # $1 arm, $2 seed
  T=$(vtag $1)_hetero_s$2
  if [ -f $E/hetero/$T.json ]; then echo "== skip $T (done)"; return; fi
  ready; echo "== $(date) run $T"
  $PYQ pilot/lora_run3.py $(vargs $1) --seed $2 --data $D --out $E/hetero $REG || echo "== FAIL $T"
}
for v in T0 TQ20 TPh20 TMag6 TQ40; do run1 $v 0; done
$PYQ - $E/hetero/lora_T0R_hetero_s0.json << 'PY' || { echo "== $(date) code guard: stop (criteria not evaluated)"; echo "== $(date) EXP71_STOPPED"; exit 0; }
import json, sys
J = json.load(open(sys.argv[1]))
u = [v["acc"] for v in J["acc_levels"]["0,0"].values() if not v["train"]]
m = sum(u) / len(u)
print(f"== code guard: T0R-L seed 0 unseen mean {m:.2f} (experiment 65: 86.65; stop if < 80) -> {'STOP' if m < 80 else 'continue'}")
sys.exit(1 if m < 80 else 0)
PY
for s in 1 2 3 4 5; do for v in T0 TQ20 TPh20 TMag6 TQ40; do run1 $v $s; done; done
echo "== $(date) EXP71_DONE"
