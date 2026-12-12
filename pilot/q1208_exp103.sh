#!/bin/bash
# 2026-12-08 (experiment 103, registered in 千问实验记录.md before running): M6t = M6 + heavy tail (cfob2.py, small_run27.py
# --cfob --cfob_tail 0.05; wifirffi_run6.py). A: WiSig ManyRx seed 2023, B0 / B2 + M6t, fold-0 stop rule as experiment 102;
# B: WiFi_RFFI 50 runs; C: held-out WiSig ManySig seed 2023 (original B0 / B2 with small_run25.py, and + M6t); D: held-out
# WiSig ManyRx seed 2024 (same four). One job at a time. Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp103.sh > runs/exp103/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp103 start"
md5sum pilot/q1208_exp103.sh pilot/small_run27.py pilot/cfob2.py pilot/wifirffi_run6.py pilot/small_run25.py pilot/cfo_shrink.py pilot/dmc_h.py
[ "$(md5sum pilot/small_run27.py | cut -c1-8)" = d080f67c ] || { echo "== small_run27.py is not d080f67c: stop"; exit 1; }
[ "$(md5sum pilot/cfob2.py | cut -c1-8)" = 8ee83c76 ] || { echo "== cfob2.py is not 8ee83c76: stop"; exit 1; }
[ "$(md5sum pilot/wifirffi_run6.py | cut -c1-8)" = 337200a9 ] || { echo "== wifirffi_run6.py is not 337200a9: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp103
DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz
mkdir -p $O/ManyRx_s2023 $O/wifi $O/ManySig_s2023 $O/ManyRx_s2024
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/diag" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
rng() {  # $1 dataset-seed key, $2 fold -> "min max" (experiment 86's table; ManyRx 2023 = experiment 80)
  case "$1-$2" in
    ManyRx2023-0) echo "1 10";; ManyRx2023-1) echo "6 40";; ManyRx2023-2|ManyRx2023-3) echo "3 20";;
    ManyRx2024-0) echo "12 80";; ManyRx2024-1|ManyRx2024-2) echo "1 10";; ManyRx2024-3) echo "3 20";;
    ManySig2023-0|ManySig2023-3) echo "1 5";; ManySig2023-1|ManySig2023-2) echo "3 20";;
  esac
}
run() {  # $1 dataset, $2 seed, $3 arm T|P, $4 fold, $5 kind plain|m6t, $6 workdir
  local r=($(rng $1$2 $4)) t extra="" script=pilot/small_run25.py
  if [ $3 = P ]; then extra="--orbit_loss sup --phs_min ${r[0]} --phs_max ${r[1]}"; fi
  if [ $5 = m6t ]; then script=pilot/small_run27.py; extra="$extra --cfob --cfob_tail 0.05"; fi
  if [ $3 = P ]; then t="smallP_$1_d64_noaug_osup_pk9sr${r[0]}-${r[1]}$([ $5 = m6t ] && echo _cfobt5)_r$4_s$2"
  else t="smallT_$1_d64_noaug$([ $5 = m6t ] && echo _cfobt5)_r$4_s$2"; fi
  [ -f "$6/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ $script --code $IB --dataset $1 --shift_aug 0 --warmup 200 --seed $2 --arm $3 $extra --workdir $6 --round $4 > $6/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "exp102 M6 self-check|eval seen_same|Error" $6/$t.log | cut -c1-200
}
# A: ManyRx seed 2023, M6t, fold 0 first
run ManyRx 2023 T 0 m6t $O/ManyRx_s2023; run ManyRx 2023 P 0 m6t $O/ManyRx_s2023
$PYQ - <<'PY' || { echo "== $(date) fold-0 stop rule hit: stop"; exit 0; }
import json
R = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
ld = lambda p: list(json.load(open(R + p))["res"].values())[0]["cond"]
m = ld("/runs/exp103/ManyRx_s2023/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_cfobt5_r0_s2023.json")
p = ld("/runs/exp80w/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json")
acc = lambda d, c: d[c]["overall"]["all"]
bad = acc(m, "CRD") < acc(p, "CRD") - 2 or acc(m, "CR") < acc(p, "CR") - 1
print("fold-0 check B2 + M6t vs original B2:", {c: (round(acc(m, c), 2), round(acc(p, c), 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
echo "== $(date) fold-0 check passed"
for r in 1 2 3; do run ManyRx 2023 T $r m6t $O/ManyRx_s2023; run ManyRx 2023 P $r m6t $O/ManyRx_s2023; done
echo "== $(date) A done"
# B: WiFi_RFFI 50 runs
for s in 0 1 2 3 4; do
  for r in 1 2 3 4 5; do
    for arm in T P; do
      if [ $arm = P ]; then t=wr_P_tr${r}_pk9sr3-20_osup_cfobt5_s${s}; else t=wr_T_tr${r}_cfobt5_s${s}; fi
      [ -f "$O/wifi/$t.json" ] && { echo "== skip $t"; continue; }
      ready; echo "== $(date) run wifi $t"
      $PYQ pilot/wifirffi_run6.py --data $DATA --workdir $O/wifi --arm $arm --train_rx $r --seed $s --cfob --cfob_tail 0.05 > $O/wifi/$t.log 2>&1 || echo "== FAIL $t"
      grep -E "mean over the 4|Error" $O/wifi/$t.log | cut -c1-160
    done
  done
done
echo "== $(date) B done"
# C: held-out ManySig seed 2023; D: held-out ManyRx seed 2024 (original B0 / B2 and + M6t)
for r in 0 1 2 3; do
  for kind in plain m6t; do run ManySig 2023 T $r $kind $O/ManySig_s2023; run ManySig 2023 P $r $kind $O/ManySig_s2023; done
done
echo "== $(date) C done"
for r in 0 1 2 3; do
  for kind in plain m6t; do run ManyRx 2024 T $r $kind $O/ManyRx_s2024; run ManyRx 2024 P $r $kind $O/ManyRx_s2024; done
done
echo "== $(date) EXP103_DONE"
