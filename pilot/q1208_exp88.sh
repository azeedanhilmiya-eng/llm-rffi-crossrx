#!/bin/bash
# 2026-12-08 13:xx (experiment 88 = experiment 87 with --cfo_remove; registered in 千问实验记录.md before running; user "写脚本并上传"): our B0 (arm T) and B2 (arm P,
# M2 |s| 3-20, 9 copies, per-copy CE) on WiFi_RFFI 20240517 under the authors' flat-fading protocol (wifirffi_run.py header):
# one training receiver (Rx1..Rx5) x seeds 0..4 x {T, P} = 50 runs, each evaluated on all 5 receivers. Smoke test first
# (30 steps each arm, no files written); every run skips when its json exists; nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp88.sh > runs/exp88/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONUTF8=1
echo "== $(date) exp88 start"
md5sum pilot/q1208_exp88.sh pilot/wifirffi_run2.py pilot/small_run25.py pilot/exp80_modules2.py data/wifi_rffi/wifirffi_20240517_w256_first500.npz
[ "$(md5sum pilot/wifirffi_run2.py | cut -c1-8)" = fa7fb0e4 ] || { echo "== wifirffi_run2.py is not fa7fb0e4: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz; E=$R/runs/exp88
mkdir -p $E
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/shen_lora" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
# smoke test (no workdir: nothing written)
for arm in T P; do
  ready
  $PYQ pilot/wifirffi_run2.py --data $DATA --arm $arm --train_rx 3 --seed 0 --max_steps 30 --cfo_remove 2>&1 | tail -12
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "== smoke test arm $arm failed: stop"; exit 1; }
done
echo "== $(date) smoke tests passed"
for s in 0 1 2 3 4; do
  for r in 1 2 3 4 5; do
    for arm in T P; do
      if [ $arm = P ]; then t=wr_P_tr${r}_pk9sr3-20_osup_cfr_s${s}; else t=wr_T_tr${r}_cfr_s${s}; fi
      if [ -f "$E/$t.json" ]; then echo "== skip $t (done)"; continue; fi
      ready; echo "== $(date) run $t"
      $PYQ pilot/wifirffi_run2.py --data $DATA --workdir $E --arm $arm --train_rx $r --seed $s --cfo_remove > $E/$t.log 2>&1 || echo "== FAIL $t"
      tail -7 $E/$t.log | grep -E "test rx|mean over|Error|stop" 
    done
  done
done
echo "== $(date) EXP87_DONE"
