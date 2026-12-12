#!/bin/bash
# 2026-12-08 (experiment 93 (dmc2 per-window CFO noise, D = D_train), registered in 千问实验记录.md before running): heavy-tailed DMC on WiSig ManyRx seed 2023.
# Fold 0 first (CFO-removed B0 / B2 already exist from experiment 89): DMC evaluation, then the registered stop rule
# (B2 + DMC CR or CRD more than 2 points below the original B2 of runs/exp80w -> stop). If it passes: CFO-removed backbones
# for folds 1-3 (wisig_cfr_run2.py; the B0 fold 1 run exists) and their DMC evaluations. Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1208_exp93.sh > runs/exp93/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp93 start"
md5sum pilot/q1208_exp93.sh pilot/dmc2.py pilot/exp93_wisig_dmc.py pilot/wisig_cfr_run2.py pilot/small_run25.py
[ "$(md5sum pilot/dmc2.py | cut -c1-8)" = eb28fe8f ] || { echo "== dmc2.py is not eb28fe8f: stop"; exit 1; }
[ "$(md5sum pilot/exp93_wisig_dmc.py | cut -c1-8)" = 14b83692 ] || { echo "== exp93_wisig_dmc.py is not 14b83692: stop"; exit 1; }
[ "$(md5sum pilot/wisig_cfr_run2.py | cut -c1-8)" = dc425ffb ] || { echo "== wisig_cfr_run2.py is not dc425ffb: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/lora_run|pilot/shen_lora" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; C=$R/runs/exp89/ManyRx_cfr2; O=$R/runs/exp93; PL=$R/runs/exp80w/ManyRx
mkdir -p $O
ready() {
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
sr() { case $1 in 0) echo "1-10";; 1) echo "6-40";; 2) echo "3-20";; 3) echo "3-20";; esac; }
evalp() {  # $1 arm T|P, $2 fold
  local t
  if [ $1 = P ]; then t="smallP_ManyRx_d64_noaug_osup_pk9sr$(sr $2)_r$2_s2023"; else t="smallT_ManyRx_d64_noaug_r$2_s2023"; fi
  [ -f "$O/dmc_$t.json" ] && { echo "== skip dmc $t"; return; }
  echo "== $(date) dmc $t"
  $PYQ pilot/exp93_wisig_dmc.py --code $IB --dataset ManyRx --round $2 --seed 2023 --run_json $C/$t.json --probs $C/probs_$t.npz --out $O/dmc_$t.json 2>&1 | tail -7
}
train() {  # $1 arm, $2 fold
  local t extra=""
  if [ $1 = P ]; then local s=$(sr $2); extra="--orbit_loss sup --phs_min ${s%-*} --phs_max ${s#*-}"; t="smallP_ManyRx_d64_noaug_osup_pk9sr${s}_r$2_s2023"; else t="smallT_ManyRx_d64_noaug_r$2_s2023"; fi
  [ -f "$C/$t.json" ] && { echo "== skip train $t"; return; }
  ready; echo "== $(date) train $t"
  $PYQ pilot/wisig_cfr_run2.py --cfo_remove --code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023 --arm $1 $extra --workdir $C --round $2 > $C/$t.log 2>&1 || echo "== FAIL train $t"
}
evalp T 0; evalp P 0
$PYQ - <<'PY' || { echo "== $(date) fold-0 stop rule hit: stop"; exit 0; }
import json
R = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
d = json.load(open(R + "/runs/exp93/dmc_smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json"))["cond"]
p = list(json.load(open(R + "/runs/exp80w/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_r0_s2023.json"))["res"].values())[0]["cond"]
bad = [c for c in ("CR", "CRD") if d[c]["dmc"] < p[c]["overall"]["all"] - 2]
print("fold-0 check B2+DMC vs original B2:", {c: (round(d[c]["dmc"], 2), round(p[c]["overall"]["all"], 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
echo "== $(date) fold-0 check passed"
for r in 1 2 3; do train T $r; evalp T $r; train P $r; evalp P $r; done
echo "== $(date) EXP93_DONE"
