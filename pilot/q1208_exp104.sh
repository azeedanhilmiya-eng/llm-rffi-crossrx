#!/bin/bash
# 2026-12-08 (experiment 104, registered in 千问实验记录.md before running; user "检验 B2 + M6"): held-out check of M6 (no tail).
# C: WiSig ManySig seed 2023, D: WiSig ManyRx seed 2024; 4 folds each; original B0 / B2 (small_run25.py) and B0 / B2 + M6
# (small_run26.py --cfob, ebe46e89 = experiment 102's code). Per group, fold 0 first; if B2 + M6 is clearly worse than the
# original B2 (CRD lower by > 2 or CR lower by > 1), that group's folds 1-3 are skipped. One job at a time; nothing deleted.
# Start: nohup bash pilot/q1208_exp104.sh > runs/exp104/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp104 start"
md5sum pilot/q1208_exp104.sh pilot/small_run26.py pilot/cfob.py pilot/small_run25.py pilot/cfo_shrink.py pilot/dmc_h.py
[ "$(md5sum pilot/small_run26.py | cut -c1-8)" = ebe46e89 ] || { echo "== small_run26.py is not ebe46e89: stop"; exit 1; }
[ "$(md5sum pilot/cfob.py | cut -c1-8)" = a03edbec ] || { echo "== cfob.py is not a03edbec: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp104
mkdir -p $O/ManySig_s2023 $O/ManyRx_s2024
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
rng() {  # experiment 86's table
  case "$1-$2" in
    ManyRx2024-0) echo "12 80";; ManyRx2024-1|ManyRx2024-2) echo "1 10";; ManyRx2024-3) echo "3 20";;
    ManySig2023-0|ManySig2023-3) echo "1 5";; ManySig2023-1|ManySig2023-2) echo "3 20";;
  esac
}
tagof() {  # $1 dataset, $2 seed, $3 arm, $4 fold, $5 kind
  local r=($(rng $1$2 $4))
  if [ $3 = P ]; then echo "smallP_$1_d64_noaug_osup_pk9sr${r[0]}-${r[1]}$([ $5 = m6 ] && echo _cfob)_r$4_s$2"
  else echo "smallT_$1_d64_noaug$([ $5 = m6 ] && echo _cfob)_r$4_s$2"; fi
}
run() {  # $1 dataset, $2 seed, $3 arm T|P, $4 fold, $5 kind plain|m6, $6 workdir
  local r=($(rng $1$2 $4)) t=$(tagof $1 $2 $3 $4 $5) extra="" script=pilot/small_run25.py
  if [ $3 = P ]; then extra="--orbit_loss sup --phs_min ${r[0]} --phs_max ${r[1]}"; fi
  if [ $5 = m6 ]; then script=pilot/small_run26.py; extra="$extra --cfob"; fi
  [ -f "$6/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ $script --code $IB --dataset $1 --shift_aug 0 --warmup 200 --seed $2 --arm $3 $extra --workdir $6 --round $4 > $6/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "exp102 M6 self-check|eval seen_same|Error" $6/$t.log | cut -c1-200
}
group() {  # $1 dataset, $2 seed, $3 workdir
  for kind in plain m6; do run $1 $2 T 0 $kind $3; run $1 $2 P 0 $kind $3; done
  $PYQ - "$3/$(tagof $1 $2 P 0 m6).json" "$3/$(tagof $1 $2 P 0 plain).json" <<'PY' || { echo "== $(date) $1 $2: fold-0 rule hit, folds 1-3 skipped"; return; }
import json, sys
ld = lambda p: list(json.load(open(p))["res"].values())[0]["cond"]
m, p = ld(sys.argv[1]), ld(sys.argv[2])
acc = lambda d, c: d[c]["overall"]["all"]
bad = acc(m, "CRD") < acc(p, "CRD") - 2 or acc(m, "CR") < acc(p, "CR") - 1
print("fold-0 check B2 + M6 vs original B2:", {c: (round(acc(m, c), 2), round(acc(p, c), 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
  for r in 1 2 3; do for kind in plain m6; do run $1 $2 T $r $kind $3; run $1 $2 P $r $kind $3; done; done
  echo "== $(date) $1 $2 done"
}
group ManySig 2023 $O/ManySig_s2023
group ManyRx 2024 $O/ManyRx_s2024
echo "== $(date) EXP104_DONE"
