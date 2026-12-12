#!/bin/bash
# 2026-12-08 (experiment 102, registered in 千问实验记录.md before running): WiFi_RFFI part, 50 runs (B0 / B2 + M6,
# wifirffi_run5.py --cfob), authors' protocol as experiment 88. Runs only if the WiSig fold-0 check of q1208_exp102.sh passed.
# Starts after the WiSig stage (EXP102_WISIG_DONE) and waits for any running small_run / wifirffi job. Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp102w.sh > runs/exp102w/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp102w start"
md5sum pilot/q1208_exp102w.sh pilot/wifirffi_run5.py pilot/small_run26.py pilot/cfob.py pilot/cfo_shrink.py
[ "$(md5sum pilot/wifirffi_run5.py | cut -c1-8)" = 3d9d0f1d ] || { echo "== wifirffi_run5.py is not 3d9d0f1d: stop"; exit 1; }
[ "$(md5sum pilot/small_run26.py | cut -c1-8)" = ebe46e89 ] || { echo "== small_run26.py is not ebe46e89: stop"; exit 1; }
[ "$(md5sum pilot/cfob.py | cut -c1-8)" = a03edbec ] || { echo "== cfob.py is not a03edbec: stop"; exit 1; }
while ! grep -qE "EXP102_WISIG_DONE|fold-0 stop rule hit" runs/exp102/stage.log; do sleep 120; done   # after the WiSig stage, one job at a time
grep -q "fold-0 check passed" runs/exp102/stage.log || { echo "== WiSig fold-0 check of experiment 102 not passed: stop"; exit 0; }
PYQ=$R/env/qwen/bin/python; W=$R/runs/exp102w
DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz
mkdir -p $W
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/diag" > /dev/null; do sleep 60; done
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
for s in 0 1 2 3 4; do
  for r in 1 2 3 4 5; do
    for arm in T P; do
      if [ $arm = P ]; then t=wr_P_tr${r}_pk9sr3-20_osup_cfob_s${s}; else t=wr_T_tr${r}_cfob_s${s}; fi
      [ -f "$W/$t.json" ] && { echo "== skip $t"; continue; }
      ready; echo "== $(date) run wifi $t"
      $PYQ pilot/wifirffi_run5.py --data $DATA --workdir $W --arm $arm --train_rx $r --seed $s --cfob > $W/$t.log 2>&1 || echo "== FAIL $t"
      grep -E "exp102 M6 self-check|mean over the 4|Error" $W/$t.log | cut -c1-160
    done
  done
done
echo "== $(date) EXP102W_DONE"
