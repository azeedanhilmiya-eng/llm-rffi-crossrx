#!/bin/bash
# 2026-12-08 12:2x (experiment 89 amendment, registered in 千问实验记录.md before running): the 16 CFO-removed WiSig runs of
# experiment 89 all stopped at the hook's self-check (the weighted v1 estimator wraps for |CFO| > 156 kHz on WiSig). Rerun them
# with the v2 estimator (coarse lag-20, fine lag-80 unwrapped; wisig_cfr_run2.py), into new folders (the failed folders are
# kept). Then, so that both datasets use the same estimator, experiment 88 again with v2 (wifirffi_run3.py --cfo_remove,
# 50 runs, runs/exp88b). Every run skips when its json exists; nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp89b.sh > runs/exp89/stage_b.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp89b start"
md5sum pilot/q1208_exp89b.sh pilot/wisig_cfr_run2.py pilot/wifirffi_run3.py pilot/small_run25.py pilot/exp80_modules2.py
[ "$(md5sum pilot/wisig_cfr_run2.py | cut -c1-8)" = dc425ffb ] || { echo "== wisig_cfr_run2.py is not dc425ffb: stop"; exit 1; }
[ "$(md5sum pilot/wifirffi_run3.py | cut -c1-8)" = c06f39d0 ] || { echo "== wifirffi_run3.py is not c06f39d0: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/lora_run|pilot/shen_lora" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp89; E8=$R/runs/exp88b
DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz
mkdir -p $E/ManyRx_cfr2 $E/ManySig_cfr2 $E8
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
rng() { case $1 in 5) echo "1 5";; 10) echo "1 10";; 20) echo "3 20";; 40) echo "6 40";; 80) echo "12 80";; esac; }
delta() { local -a v; case $1 in ManyRx) v=(10 40 20 20);; ManySig) v=(5 20 20 5);; esac; echo "${v[$2]}"; }
run() {  # $1 arm T|P, $2 dataset, $3 fold, $4 workdir
  local extra="" t
  if [ $1 = P ]; then set -- "$@" $(rng "$(delta "$2" "$3")"); extra="--orbit_loss sup --phs_min $5 --phs_max $6"; t="smallP_$2_d64_noaug_osup_pk9sr$5-$6_r$3_s2023"
  else t="smallT_$2_d64_noaug_r$3_s2023"; fi
  if [ -f "$4/$t.json" ]; then echo "== skip $4/$t (done)"; return; fi
  ready; echo "== $(date) run $4/$t"
  $PYQ pilot/wisig_cfr_run2.py --cfo_remove --code $IB --dataset $2 --shift_aug 0 --warmup 200 --seed 2023 \
    --arm $1 $extra --workdir $4 --round $3 > $4/$t.log 2>&1 || echo "== FAIL $4/$t"
  grep -E "AssertionError|Error" $4/$t.log | tail -2
}
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
for r in 0 1 2 3; do run T ManyRx $r $E/ManyRx_cfr2; run P ManyRx $r $E/ManyRx_cfr2; done
for r in 0 1 2 3; do run T ManySig $r $E/ManySig_cfr2; run P ManySig $r $E/ManySig_cfr2; done
echo "== $(date) WISIG_CFR2_DONE"
for s in 0 1 2 3 4; do
  for r in 1 2 3 4 5; do
    for arm in T P; do
      if [ $arm = P ]; then t=wr_P_tr${r}_pk9sr3-20_osup_cfr_s${s}; else t=wr_T_tr${r}_cfr_s${s}; fi
      if [ -f "$E8/$t.json" ]; then echo "== skip $t (done)"; continue; fi
      ready; echo "== $(date) run exp88b $t"
      $PYQ pilot/wifirffi_run3.py --data $DATA --workdir $E8 --arm $arm --train_rx $r --seed $s --cfo_remove > $E8/$t.log 2>&1 || echo "== FAIL $t"
    done
  done
done
echo "== $(date) EXP89B_DONE"
