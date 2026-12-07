#!/bin/bash
# 2026-12-05 (user: "数据定强度的方法"). Experiment 78, LoRa part, pre-registered in 千问实验记录.md: the strength of the random
# smooth all-pass (TPh) is chosen on held-out training receivers. lora_run5.py (md5 ee31d430 = lora_run4.py + --holdout).
#   strengths 0 (T0), 5 ([1, 5]), 10 ([1, 10]), 20 ([3, 20]), 40 ([6, 40]), 80 ([12, 80]); all --wd 1e-4 --label_smooth 0.1.
#   inner: each of the 5 training receivers held out in turn, seeds 0, 1 (60 runs) -> runs/exp78l/inner;
#   full curve: TPh 5 / 10 / 40 / 80 on all 5 training receivers, seeds 0-5 (24 runs) -> runs/exp78l/full
#   (T0 and TPh20 come from experiment 71).
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) exp78l start"
md5sum pilot/q1205_01_exp78l.sh pilot/lora_run5.py
[ "$(md5sum pilot/lora_run5.py | cut -c1-8)" = ee31d430 ] || { echo "== lora_run5.py is not ee31d430: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; D=$R/data/lora_spec; E=$R/runs/exp78l
mkdir -p $E/smoke $E/inner $E/full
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
vargs() { case $1 in 0) echo "--arm T0";; 5) echo "--arm TPh --pmin 1 --pmax 5";; 10) echo "--arm TPh --pmin 1 --pmax 10";;
          20) echo "--arm TPh --pmin 3 --pmax 20";; 40) echo "--arm TPh --pmin 6 --pmax 40";; 80) echo "--arm TPh --pmin 12 --pmax 80";; esac; }
vtag() { case $1 in 0) echo lora_T0;; *) echo lora_TPh$1;; esac; }
ready; echo "== $(date) exp78l self-check"
$PYQ pilot/lora_run5.py $(vargs 5) --seed 0 --data $D --out $E/smoke $REG --holdout rtl_1 --selfcheck_only || { echo "== FAIL exp78l self-check: stop"; exit 1; }
if [ ! -f $E/smoke/lora_TPh5_hortl_1R_hetero_s0_smoke.json ]; then
  ready; echo "== $(date) exp78l smoke"
  $PYQ pilot/lora_run5.py $(vargs 5) --seed 0 --data $D --out $E/smoke $REG --holdout rtl_1 --max_steps 20 || { echo "== FAIL exp78l smoke: stop"; exit 1; }
fi
echo "== $(date) exp78l smoke ok"
runi() {  # $1 strength, $2 held-out receiver, $3 seed
  T=$(vtag $1)_ho${2}R_hetero_s$3
  if [ -f $E/inner/$T.json ]; then echo "== skip $T (done)"; return; fi
  ready; echo "== $(date) run $T"
  $PYQ pilot/lora_run5.py $(vargs $1) --holdout $2 --seed $3 --data $D --out $E/inner $REG || echo "== FAIL $T"
}
runf() {  # $1 strength, $2 seed
  T=$(vtag $1)R_hetero_s$2
  if [ -f $E/full/$T.json ]; then echo "== skip $T (done)"; return; fi
  ready; echo "== $(date) run $T"
  $PYQ pilot/lora_run5.py $(vargs $1) --seed $2 --data $D --out $E/full $REG || echo "== FAIL $T"
}
for s in 0 1; do for h in rtl_1 pluto_1 b200_1 b200_mini_1 b210_1; do for d in 0 5 10 20 40 80; do runi $d $h $s; done; done; done
echo "== $(date) EXP78L_INNER_DONE"
for s in 0 1 2 3 4 5; do for d in 5 10 40 80; do runf $d $s; done; done
echo "== $(date) EXP78L_DONE"
