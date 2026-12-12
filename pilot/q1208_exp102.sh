#!/bin/bash
# 2026-12-08 (experiment 102, registered in 千问实验记录.md before running): M6, the drift-marginalised CFO branch
# (small_run26.py --cfob, cfob.py), WiSig ManyRx seed 2023. Fold 0 first: B0 + M6, B2 + M6 and the diagnostic arm
# (shrinkage + M2 + M3 sd 1853 Hz: wisig_cfr_run3.py around the unchanged small_run25.py); registered stop rule; then folds
# 1-3 (M6 arms, and the shrinkage-only backbones as the ablation). Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp102.sh > runs/exp102/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp102 start"
md5sum pilot/q1208_exp102.sh pilot/small_run26.py pilot/cfob.py pilot/cfo_shrink.py pilot/dmc_h.py pilot/wisig_cfr_run3.py pilot/small_run25.py
[ "$(md5sum pilot/small_run26.py | cut -c1-8)" = ebe46e89 ] || { echo "== small_run26.py is not ebe46e89: stop"; exit 1; }
[ "$(md5sum pilot/cfob.py | cut -c1-8)" = a03edbec ] || { echo "== cfob.py is not a03edbec: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
[ "$(md5sum pilot/wisig_cfr_run3.py | cut -c1-8)" = 12f1e0d4 ] || { echo "== wisig_cfr_run3.py is not 12f1e0d4: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/diag" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; C=$R/runs/exp102/ManyRx; G=$R/runs/exp102/diag_m3; A=$R/runs/exp102/shrink
mkdir -p $C $G $A
ready() {
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
sr() { case $1 in 0) echo "1-10";; 1) echo "6-40";; 2) echo "3-20";; 3) echo "3-20";; esac; }
pextra() { local s=$(sr $1); echo "--orbit_loss sup --phs_min ${s%-*} --phs_max ${s#*-}"; }
train() {  # $1 arm, $2 fold: backbone + M6
  local t extra=""
  if [ $1 = P ]; then t="smallP_ManyRx_d64_noaug_osup_pk9sr$(sr $2)_cfob_r$2_s2023"; extra=$(pextra $2); else t="smallT_ManyRx_d64_noaug_cfob_r$2_s2023"; fi
  [ -f "$C/$t.json" ] && { echo "== skip train $t"; return; }
  ready; echo "== $(date) train $t"
  $PYQ pilot/small_run26.py --code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023 --arm $1 $extra --cfob --workdir $C --round $2 > $C/$t.log 2>&1 || echo "== FAIL train $t"
  grep -E "exp102 calibration|exp102 M6 self-check|eval seen_same|Error" $C/$t.log | cut -c1-230
}
diag() {  # fold 0 only: shrinkage + M2 + M3 (sd 1853 Hz = fold 0's tau), the diagnostic arm
  local t=smallP_ManyRx_d64_noaug_osup_pk9sr1-10_cfo1853_r0_s2023
  [ -f "$G/$t.json" ] && { echo "== skip diag $t"; return; }
  ready; echo "== $(date) diag $t"
  $PYQ pilot/wisig_cfr_run3.py --code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023 --arm P $(pextra 0) --cfo_sd 1853 --workdir $G --round 0 > $G/$t.log 2>&1 || echo "== FAIL diag $t"
  grep -E "exp82 M3 self-check|eval seen_same|Error" $G/$t.log | cut -c1-230
}
shrink() {  # $1 arm, $2 fold: shrinkage-only backbone (experiment 96's setting), the ablation
  local t extra=""
  if [ $1 = P ]; then t="smallP_ManyRx_d64_noaug_osup_pk9sr$(sr $2)_r$2_s2023"; extra=$(pextra $2); else t="smallT_ManyRx_d64_noaug_r$2_s2023"; fi
  [ -f "$A/$t.json" ] && { echo "== skip shrink $t"; return; }
  ready; echo "== $(date) shrink $t"
  $PYQ pilot/wisig_cfr_run3.py --code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023 --arm $1 $extra --workdir $A --round $2 > $A/$t.log 2>&1 || echo "== FAIL shrink $t"
  grep -E "eval seen_same|Error" $A/$t.log | cut -c1-200
}
train T 0; train P 0; diag
$PYQ - <<'PY' || { echo "== $(date) fold-0 stop rule hit: stop"; exit 0; }
import json
R = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
ld = lambda p: list(json.load(open(R + p))["res"].values())[0]["cond"]
m = ld("/runs/exp102/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_cfob_r0_s2023.json")
p = ld("/runs/exp80w/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json")
acc = lambda d, c: d[c]["overall"]["all"]
print("fold-0 report: B0 + M6", {c: round(acc(ld("/runs/exp102/ManyRx/smallT_ManyRx_d64_noaug_cfob_r0_s2023.json"), c), 2) for c in ("CR", "CRD")})
try:
    print("fold-0 report: diagnostic arm (shrinkage + M2 + M3)", {c: round(acc(ld("/runs/exp102/diag_m3/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_cfo1853_r0_s2023.json"), c), 2) for c in ("CR", "CRD")})
except Exception as e:
    print("fold-0 report: diagnostic arm missing:", e)
bad = acc(m, "CRD") < acc(p, "CRD") - 2 or acc(m, "CR") < acc(p, "CR") - 1
print("fold-0 check B2 + M6 vs original B2:", {c: (round(acc(m, c), 2), round(acc(p, c), 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
echo "== $(date) fold-0 check passed"
for r in 1 2 3; do train T $r; train P $r; done
for r in 1 2 3; do shrink T $r; shrink P $r; done
echo "== $(date) EXP102_WISIG_DONE"
