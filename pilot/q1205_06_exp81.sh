#!/bin/bash
# 2026-12-05 21:4x (experiment 81, pre-registered in 千问实验记录.md at 21:16, amended 21:24; user "Register it"):
# per-direction measurement on experiment 80's B0..B3 weights, inference only (exp81_measure.py with exp81_dirs.py).
# First a smoke run (fold 0, 600 windows, 1 draw) into runs/exp81/smoke; the full run only when the smoke run ends with
# EXP81_MEASURE_DONE. The script refuses to overwrite outputs; nothing is deleted. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp81 start"
md5sum pilot/q1205_06_exp81.sh pilot/exp81_measure.py pilot/exp81_dirs.py pilot/exp80_modules2.py
[ "$(md5sum pilot/exp81_measure.py | cut -c1-8)" = 8ade3dbe ] || { echo "== exp81_measure.py is not 8ade3dbe: stop"; exit 1; }
[ "$(md5sum pilot/exp81_dirs.py | cut -c1-8)" = 6cfcca50 ] || { echo "== exp81_dirs.py is not 6cfcca50: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/shen_lora|pilot/exp81_measure" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; W=$R/runs/exp80w/ManyRx; O=$R/runs/exp81
mkdir -p $O
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 20000 ] 2>/dev/null && break
  echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
SL=$O/smoke_$(date +%H%M%S).log
echo "== $(date) exp81 smoke (log $SL)"
$PYQ pilot/exp81_measure.py --code $IB --w $W --out $O --smoke > $SL 2>&1
cat $SL
grep -q EXP81_MEASURE_DONE $SL || { echo "== FAIL exp81 smoke: stop"; exit 1; }
echo "== $(date) exp81 full"
$PYQ pilot/exp81_measure.py --code $IB --w $W --out $O || echo "== FAIL exp81 full"
echo "== $(date) EXP81_DONE"
