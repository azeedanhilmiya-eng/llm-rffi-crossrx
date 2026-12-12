#!/bin/bash
# 2026-12-08 (experiment 89, registered in 千问实验记录.md before running; user "先在 WiSig 上验证"): B0 (arm T) and B2 (arm P,
# experiment 78's inner-rule strengths for seed 2023) on WiSig ManyRx and ManySig, seed 2023, folds 0-3, with every window's
# own CFO removed (wisig_cfr_run.py --cfo_remove around the unchanged small_run25.py). Plus: B2 ManySig seed 2023 WITHOUT
# removal (no such run existed), and guard G = B0 ManyRx fold 0 through the wrapper without removal (must reproduce
# runs/exp80w/ManyRx/smallT_ManyRx_d64_noaug_r0_s2023.json exactly). Every run skips when its json exists; nothing is
# deleted or overwritten. Start: nohup bash pilot/q1208_exp89.sh > runs/exp89/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp89 start"
md5sum pilot/q1208_exp89.sh pilot/wisig_cfr_run.py pilot/small_run25.py pilot/exp80_modules2.py pilot/exp82_modules.py pilot/exp84_modules.py
[ "$(md5sum pilot/wisig_cfr_run.py | cut -c1-8)" = 1feb40e8 ] || { echo "== wisig_cfr_run.py is not 1feb40e8: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
[ "$(md5sum pilot/exp82_modules.py | cut -c1-8)" = fc527926 ] || { echo "== exp82_modules.py is not fc527926: stop"; exit 1; }
[ "$(md5sum pilot/exp84_modules.py | cut -c1-8)" = 18bca670 ] || { echo "== exp84_modules.py is not 18bca670: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/lora_run|pilot/shen_lora" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp89
mkdir -p $E/guard $E/ManyRx_cfr $E/ManySig_cfr $E/ManySig_plain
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
run() {  # $1 arm T|P, $2 dataset, $3 fold, $4 workdir, $5 cfr|plain
  local extra="" t
  if [ $1 = P ]; then set -- "$@" $(rng "$(delta "$2" "$3")"); extra="--orbit_loss sup --phs_min $6 --phs_max $7"; t="smallP_$2_d64_noaug_osup_pk9sr$6-$7_r$3_s2023"
  else t="smallT_$2_d64_noaug_r$3_s2023"; fi
  if [ -f "$4/$t.json" ]; then echo "== skip $4/$t (done)"; return; fi
  ready; echo "== $(date) run $5 $4/$t"
  $PYQ pilot/wisig_cfr_run.py $([ $5 = cfr ] && echo --cfo_remove) --code $IB --dataset $2 --shift_aug 0 --warmup 200 --seed 2023 \
    --arm $1 $extra --workdir $4 --round $3 > $4/$t.log 2>&1 || echo "== FAIL $4/$t"
  grep -E "CR|stop|Error|assert" $4/$t.log | tail -3
}
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
run T ManyRx 0 $E/guard plain
for r in 0 1 2 3; do run T ManyRx $r $E/ManyRx_cfr cfr; run P ManyRx $r $E/ManyRx_cfr cfr; done
for r in 0 1 2 3; do run T ManySig $r $E/ManySig_cfr cfr; run P ManySig $r $E/ManySig_cfr cfr; run P ManySig $r $E/ManySig_plain plain; done
echo "== $(date) EXP89_DONE"
