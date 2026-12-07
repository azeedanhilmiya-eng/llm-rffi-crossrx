#!/bin/bash
# 2026-12-05 (user: "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"). Experiment 76, pre-registered in 千问实验记录.md:
# Shen et al.'s AWGN and CIS on our LoRa model. lora_run4.py (md5 c92aefd0 = lora_run3.py + --awgn / --front cis);
# arms N (spectrum + AWGN 0-49 dB), C (CIS), CN (CIS + AWGN), all --wd 1e-4 --label_smooth 0.1; seeds 0-5.
#   1. self-checks (--selfcheck_only);  2. smoke (20 steps);  3. seeds 0-5.   T0 comes from experiment 71.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) exp76 start"
md5sum pilot/q1204_07_exp76.sh pilot/lora_run4.py
[ "$(md5sum pilot/lora_run4.py | cut -c1-8)" = c92aefd0 ] || { echo "== lora_run4.py is not c92aefd0: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; D=$R/data/lora_spec; E=$R/runs/exp76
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
vargs() { case $1 in N) echo "--arm T0 --awgn 0,49";; C) echo "--arm T0 --front cis";; CN) echo "--arm T0 --front cis --awgn 0,49";; esac; }
vtag() { case $1 in N) echo lora_T0_awgn0-49R;; C) echo lora_T0_cisR;; CN) echo lora_T0_cis_awgn0-49R;; esac; }
OKV=""   # a failed self-check or smoke drops only that arm
for v in N C CN; do
  ready; echo "== $(date) exp76 self-check $v"
  $PYQ pilot/lora_run4.py $(vargs $v) --seed 0 --data $D --out $E/smoke $REG --selfcheck_only || { echo "== FAIL exp76 self-check $v: this arm is dropped"; continue; }
  if [ ! -f $E/smoke/$(vtag $v)_hetero_s0_smoke.json ]; then
    ready; echo "== $(date) exp76 smoke $v"
    $PYQ pilot/lora_run4.py $(vargs $v) --seed 0 --data $D --out $E/smoke $REG --max_steps 20 || echo "== FAIL exp76 smoke $v: this arm is dropped"
  fi
  [ -f $E/smoke/$(vtag $v)_hetero_s0_smoke.json ] && OKV="$OKV $v"
done
echo "== $(date) exp76 smoke done; arms kept:$OKV"
run1() {  # $1 arm, $2 seed
  case " $OKV " in *" $1 "*) ;; *) return;; esac
  T=$(vtag $1)_hetero_s$2
  if [ -f $E/hetero/$T.json ]; then echo "== skip $T (done)"; return; fi
  ready; echo "== $(date) run $T"
  $PYQ pilot/lora_run4.py $(vargs $1) --seed $2 --data $D --out $E/hetero $REG || echo "== FAIL $T"
}
for s in 0 1 2 3 4 5; do for v in N C CN; do run1 $v $s; done; done
echo "== $(date) EXP76_DONE"
