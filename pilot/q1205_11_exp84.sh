#!/bin/bash
# 2026-12-07 17:2x (experiment 84, pre-registered in 千问实验记录.md at 17:02, self-check 2 amended 17:1x; user "做窗内自校准层").
#   B6 = B0 + M5 (arm T --wsc: window self-calibration branch);
#   B7 = B0 + M2 + M5 (arm P --wsc; |s| range per fold as experiment 80's B2: fold 0 [1, 10], fold 1 [6, 40], folds 2-3 [3, 20]).
#   B0 and B2 come from experiment 80 (runs/exp80w/ManyRx). Guard (registered): B0's fold 0 rerun with small_run25.py must
#   match experiment 80's B0 fold 0 within 0.05 (CR and CRD); written to guard_b0.txt (the stage goes on either way, the
#   evaluation reads it). Fold-0 stop rule (registered): an arm whose fold-0 CR and CRD are both >= 3.0 below B0's is not run
#   on folds 1-3.
# small_run25.py (= small_run24.py + --wsc) with exp80_modules2.py, exp82_modules.py and exp84_modules.py. Every run skips when
# its json exists; nothing is deleted or overwritten. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp84 start"
md5sum pilot/q1205_11_exp84.sh pilot/small_run25.py pilot/exp80_modules2.py pilot/exp82_modules.py pilot/exp84_modules.py
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/exp84_modules.py | cut -c1-8)" = 18bca670 ] || { echo "== exp84_modules.py is not 18bca670: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
[ "$(md5sum pilot/exp82_modules.py | cut -c1-8)" = fc527926 ] || { echo "== exp82_modules.py is not fc527926: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/shen_lora|pilot/exp81_measure" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp84; E80=$R/runs/exp80w/ManyRx
mkdir -p $E/smoke $E/guard $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
C="--code $IB --dataset ManyRx --shift_aug 0 --warmup 200 --seed 2023"
rng() { case $1 in 0) echo "1 10";; 1) echo "6 40";; *) echo "3 20";; esac; }
args() {  # $1 arm (B0, B6, B7), $2 fold
  set -- $1 $2 $(rng $2)
  case $1 in
    B0) echo "--arm T";;
    B6) echo "--arm T --wsc";;
    B7) echo "--arm P --orbit_loss sup --phs_min $3 --phs_max $4 --wsc";;
  esac
}
tag() {  # $1 arm, $2 fold
  set -- $1 $2 $(rng $2)
  case $1 in
    B0) echo "smallT_ManyRx_d64_noaug_r$2_s2023";;
    B6) echo "smallT_ManyRx_d64_noaug_wsc_r$2_s2023";;
    B7) echo "smallP_ManyRx_d64_noaug_osup_pk9sr$3-$4_wsc_r$2_s2023";;
  esac
}
# smoke: M5 alone (arm T --wsc) and M2 + M5 (arm P --wsc), 30 steps; the registered self-checks run inside
for sm in B6 B7; do
  if [ ! -f $E/smoke/$(tag $sm 0).json ]; then
    ready; echo "== $(date) exp84 smoke $sm"
    $PYQ pilot/small_run25.py $C --workdir $E/smoke $(args $sm 0) --round 0 --max_steps 30 || { echo "== FAIL exp84 smoke $sm: stop"; exit 1; }
  fi
done
echo "== $(date) exp84 smoke ok"
# guard: B0 fold 0 again with small_run25.py
if [ ! -f $E/guard/$(tag B0 0).json ]; then
  ready; echo "== $(date) exp84 guard B0 fold 0"
  $PYQ pilot/small_run25.py $C --workdir $E/guard $(args B0 0) --round 0 || echo "== FAIL exp84 guard"
fi
$PYQ - "$E/guard/$(tag B0 0).json" "$E80/$(tag B0 0).json" > $E/guard_b0.txt <<'PYEOF'
import json, os, sys
acc = []
for p in sys.argv[1:3]:
    if not os.path.exists(p):
        print(f"missing {p}"); print("GUARD FAIL"); sys.exit(0)
    c = json.load(open(p))["res"]["r0_s2023"]["cond"]
    acc.append((c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]))
print(f"rerun {acc[0][0]:.4f}/{acc[0][1]:.4f} exp80 {acc[1][0]:.4f}/{acc[1][1]:.4f}")
print("GUARD " + ("OK" if all(abs(a - b) <= 0.05 for a, b in zip(acc[0], acc[1])) else "FAIL"))
PYEOF
cat $E/guard_b0.txt
run() {  # $1 arm, $2 fold
  t=$(tag $1 $2)
  if [ -f $E/ManyRx/$t.json ]; then echo "== skip $t (done)"; return; fi
  ready; echo "== $(date) run $t"
  $PYQ pilot/small_run25.py $C --workdir $E/ManyRx $(args $1 $2) --round $2 || echo "== FAIL $t"
}
for m in B6 B7; do run $m 0; done
# fold-0 stop rule against experiment 80's B0 fold 0
$PYQ - "$E80/$(tag B0 0).json" "$E/ManyRx/$(tag B6 0).json" "$E/ManyRx/$(tag B7 0).json" > $E/fold0_rule.txt <<'PYEOF'
import json, os, sys
acc = {}
for m, p in zip(("B0", "B6", "B7"), sys.argv[1:4]):
    if os.path.exists(p):
        c = json.load(open(p))["res"]["r0_s2023"]["cond"]
        acc[m] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
stop = [m for m in ("B6", "B7") if m not in acc or ("B0" in acc and acc[m][0] <= acc["B0"][0] - 3.0 and acc[m][1] <= acc["B0"][1] - 3.0)]
if "B0" not in acc:
    stop = ["B6", "B7"]
print("fold0 " + " ".join(f"{m} {v[0]:.2f}/{v[1]:.2f}" for m, v in acc.items()))
print("STOP " + " ".join(stop))
PYEOF
cat $E/fold0_rule.txt
STOP=$(grep '^STOP' $E/fold0_rule.txt | cut -c6-)
for r in 1 2 3; do
  for m in B6 B7; do
    case " $STOP " in *" $m "*) echo "== $m stopped by the fold-0 rule: fold $r not run";; *) run $m $r;; esac
  done
done
echo "== $(date) EXP84_DONE"
