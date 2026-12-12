#!/bin/bash
# 2026-12-08 (experiment 96, registered in 千问实验记录.md before running): shrinkage CFO removal. WiSig ManyRx seed 2023
# B0 / B2 backbones (wisig_cfr_run3.py around the unchanged small_run25.py) + DMC evaluation (exp93_wisig_dmc.py), fold 0
# first with the registered stop rule; then folds 1-3; then WiFi_RFFI 50 runs (wifirffi_run4.py --cfo_shrink).
# Nothing is deleted or overwritten.   Start: nohup bash pilot/q1208_exp96.sh > runs/exp96/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp96 start"
md5sum pilot/q1208_exp96.sh pilot/cfo_shrink.py pilot/wisig_cfr_run3.py pilot/wifirffi_run4.py pilot/exp93_wisig_dmc.py pilot/dmc2.py pilot/small_run25.py
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/wisig_cfr_run3.py | cut -c1-8)" = 12f1e0d4 ] || { echo "== wisig_cfr_run3.py is not 12f1e0d4: stop"; exit 1; }
[ "$(md5sum pilot/wifirffi_run4.py | cut -c1-8)" = d261a0e2 ] || { echo "== wifirffi_run4.py is not d261a0e2: stop"; exit 1; }
[ "$(md5sum pilot/exp93_wisig_dmc.py | cut -c1-8)" = 14b83692 ] || { echo "== exp93_wisig_dmc.py is not 14b83692: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/diag9" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; C=$R/runs/exp96/ManyRx; O=$R/runs/exp96; W=$R/runs/exp96w
DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz
mkdir -p $C $W
ready() {
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
sr() { case $1 in 0) echo "1-10";; 1) echo "6-40";; 2) echo "3-20";; 3) echo "3-20";; esac; }
name() { if [ $1 = P ]; then echo "smallP_ManyRx_d64_noaug_osup_pk9sr$(sr $2)_r$2_s2023"; else echo "smallT_ManyRx_d64_noaug_r$2_s2023"; fi; }
train() {  # $1 arm, $2 fold
  local t=$(name $1 $2) extra=""
  if [ $1 = P ]; then local s=$(sr $2); extra="--orbit_loss sup --phs_min ${s%-*} --phs_max ${s#*-}"; fi
  [ -f "$C/$t.json" ] && { echo "== skip train $t"; return; }
  ready; echo "== $(date) train $t"
  $PYQ pilot/wisig_cfr_run3.py --code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023 --arm $1 $extra --workdir $C --round $2 > $C/$t.log 2>&1 || echo "== FAIL train $t"
  grep -E "calibration|eval seen_same|AssertionError" $C/$t.log | cut -c1-200
}
evalp() {  # $1 arm, $2 fold
  local t=$(name $1 $2)
  [ -f "$O/dmc_$t.json" ] && { echo "== skip dmc $t"; return; }
  echo "== $(date) dmc $t"
  $PYQ pilot/exp93_wisig_dmc.py --code $IB --dataset ManyRx --round $2 --seed 2023 --run_json $C/$t.json --probs $C/probs_$t.npz --out $O/dmc_$t.json 2>&1 | tail -6
}
train T 0; evalp T 0; train P 0; evalp P 0
$PYQ - <<'PY' || { echo "== $(date) fold-0 stop rule hit: stop"; exit 0; }
import json
R = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
d = json.load(open(R + "/runs/exp96/dmc_smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json"))["cond"]
p = list(json.load(open(R + "/runs/exp80w/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json"))["res"].values())[0]["cond"]
bad = [c for c in ("CR", "CRD") if d[c]["dmc"] < p[c]["overall"]["all"] - 2]
print("fold-0 check B2+DMC vs original B2:", {c: (round(d[c]["backbone"], 2), round(d[c]["dmc"], 2), round(p[c]["overall"]["all"], 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
echo "== $(date) fold-0 check passed"
for r in 1 2 3; do train T $r; evalp T $r; train P $r; evalp P $r; done
echo "== $(date) WISIG_DONE"
for s in 0 1 2 3 4; do
  for r in 1 2 3 4 5; do
    for arm in T P; do
      if [ $arm = P ]; then t=wr_P_tr${r}_pk9sr3-20_osup_cfs_s${s}; else t=wr_T_tr${r}_cfs_s${s}; fi
      [ -f "$W/$t.json" ] && { echo "== skip $t"; continue; }
      ready; echo "== $(date) run wifi $t"
      $PYQ pilot/wifirffi_run4.py --data $DATA --workdir $W --arm $arm --train_rx $r --seed $s --cfo_shrink > $W/$t.log 2>&1 || echo "== FAIL $t"
    done
  done
done
echo "== $(date) EXP96_DONE"
