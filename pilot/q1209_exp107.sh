#!/bin/bash
# 2026-12-09 (experiment 107, registered in 千问实验记录.md before running; user "补跑，接在 106 后"): controls for the paper's
# tables with frozen code; waits until experiment 106's stage script has ended.
# A: B2 with CFO removal only (wisig_cfr_run2.py --cfo_remove, dc425ffb, around small_run25.py) on ManySig seed 2023 and
#    ManyRx seed 2024, 4 folds each (table 2; ManyRx 2023 exists from experiments 89 / 93).
# B: B0, B2 (small_run25.py) and B2 + M6 (small_run26.py --cfob, ebe46e89) on ManySig seeds 2024, 2025 and ManyRx seed 2025,
#    4 folds each (table 1 over three seeds and both subsets).
# M2 strengths from experiment 86's table. No fold-0 stop rule (user). One job at a time. Nothing deleted or overwritten.
# Start: nohup bash pilot/q1209_exp107.sh > runs/exp107/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp107 queued; waiting for experiment 106's stage script to end"
while pgrep -f "pilot/q1209_exp106.sh" > /dev/null; do sleep 60; done
echo "== $(date) exp107 start"
md5sum pilot/q1209_exp107.sh pilot/small_run25.py pilot/small_run26.py pilot/cfob.py pilot/cfo_shrink.py pilot/dmc_h.py pilot/wisig_cfr_run2.py
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/small_run26.py | cut -c1-8)" = ebe46e89 ] || { echo "== small_run26.py is not ebe46e89: stop"; exit 1; }
[ "$(md5sum pilot/cfob.py | cut -c1-8)" = a03edbec ] || { echo "== cfob.py is not a03edbec: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
[ "$(md5sum pilot/wisig_cfr_run2.py | cut -c1-8)" = dc425ffb ] || { echo "== wisig_cfr_run2.py is not dc425ffb: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp107
mkdir -p $O/ManySig_s2023_cfr $O/ManyRx_s2024_cfr $O/ManySig_s2024 $O/ManySig_s2025 $O/ManyRx_s2025
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/diag" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
delta() {  # $1 dataset, $2 seed, $3 fold -> experiment 86's table (experiment 78's selected delta)
  local -a v
  case "$1:$2" in
    ManyRx:2023) v=(10 40 20 20);; ManyRx:2024) v=(80 10 10 20);; ManyRx:2025) v=(10 10 20 20);;
    ManySig:2023) v=(5 20 20 5);; ManySig:2024) v=(10 5 10 80);; ManySig:2025) v=(10 40 80 5);;
  esac
  echo "${v[$3]}"
}
rng() { case $(delta $1 $2 $3) in 5) echo "1 5";; 10) echo "1 10";; 20) echo "3 20";; 40) echo "6 40";; 80) echo "12 80";; esac; }
run() {  # $1 dataset, $2 seed, $3 arm T|P, $4 fold, $5 kind plain|m6|cfr, $6 workdir
  local r=($(rng $1 $2 $4)) t extra="" pre="" script=pilot/small_run25.py
  if [ $3 = P ]; then extra="--orbit_loss sup --phs_min ${r[0]} --phs_max ${r[1]}"; t="smallP_$1_d64_noaug_osup_pk9sr${r[0]}-${r[1]}"
  else t="smallT_$1_d64_noaug"; fi
  case $5 in m6) script=pilot/small_run26.py; extra="$extra --cfob"; t="${t}_cfob";; cfr) script=pilot/wisig_cfr_run2.py; pre="--cfo_remove";; esac
  t="${t}_r$4_s$2"
  [ -f "$6/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t ($5)"
  $PYQ $script $pre --code $IB --dataset $1 --shift_aug 0 --warmup 200 --seed $2 --arm $3 $extra --workdir $6 --round $4 > $6/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "exp102 M6 self-check|eval seen_same|Error|Traceback" $6/$t.log | cut -c1-200
}
# A: CFO removal only, B2
for r in 0 1 2 3; do run ManySig 2023 P $r cfr $O/ManySig_s2023_cfr; done
for r in 0 1 2 3; do run ManyRx 2024 P $r cfr $O/ManyRx_s2024_cfr; done
echo "== $(date) A done"
# B: B0, B2, B2 + M6 on the remaining seeds
for ds in "ManySig 2024" "ManySig 2025" "ManyRx 2025"; do
  set -- $ds
  for r in 0 1 2 3; do
    run $1 $2 T $r plain $O/$1_s$2; run $1 $2 P $r plain $O/$1_s$2; run $1 $2 P $r m6 $O/$1_s$2
  done
done
echo "== $(date) EXP107_DONE"
