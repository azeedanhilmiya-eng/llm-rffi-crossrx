#!/bin/bash
# 2026-12-05 19:4x (experiment 80, WiSig part; registered 19:01, amended 19:11, 19:18 and 19:33; user "M1 只做幅度，按这个改登记
# 重跑"). M1 is now the amplitude-only M1a (--lsc_amp). This stage runs the two arms with M1a:
#   B1 = B0 + M1a (arm T --lsc_amp); B3 = B0 + M1a + M2 (arm P, 9 copies, per-copy cross-entropy, --lsc_amp; |s| range per
#   fold from experiment 78's inner rule: fold 0 [1, 10], fold 1 [6, 40], folds 2 and 3 [3, 20]).
#   B0 and B2 come from q1205_04_exp80w_b (same folder). Fold-0 stop rule (registered): an arm whose fold-0 CR and CRD are both
#   >= 3.0 below B0's is not run on folds 1-3.
# small_run23.py (= small_run22.py + --lsc_amp) with exp80_modules2.py (= exp80_modules.py + M1a). Every run skips when its
# json exists; nothing is deleted or overwritten. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp80w_c start"
md5sum pilot/q1205_05_exp80w_c.sh pilot/small_run23.py pilot/exp80_modules2.py
[ "$(md5sum pilot/small_run23.py | cut -c1-8)" = ea597844 ] || { echo "== small_run23.py is not ea597844: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/shen_lora" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp80w
mkdir -p $E/smoke $E/ManyRx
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
args() {  # $1 arm (B1, B3), $2 fold
  set -- $1 $2 $(rng $2)
  case $1 in
    B1) echo "--arm T --lsc_amp";;
    B3) echo "--arm P --orbit_loss sup --phs_min $3 --phs_max $4 --lsc_amp";;
  esac
}
tag() {  # $1 arm, $2 fold
  set -- $1 $2 $(rng $2)
  case $1 in
    B0) echo "smallT_ManyRx_d64_noaug_r$2_s2023";;
    B1) echo "smallT_ManyRx_d64_noaug_lsca_r$2_s2023";;
    B3) echo "smallP_ManyRx_d64_noaug_osup_pk9sr$3-$4_lsca_r$2_s2023";;
  esac
}
# smoke: M1a + M2 (arm P) and M1a alone (arm T), 20 steps; the registered self-checks run inside
for sm in B3 B1; do
  if [ ! -f $E/smoke/$(tag $sm 0).json ]; then
    ready; echo "== $(date) exp80w_c smoke $sm"
    $PYQ pilot/small_run23.py $C --workdir $E/smoke $(args $sm 0) --round 0 --max_steps 20 || { echo "== FAIL exp80w_c smoke $sm: stop"; exit 1; }
  fi
done
echo "== $(date) exp80w_c smoke ok"
run() {  # $1 arm, $2 fold
  t=$(tag $1 $2)
  if [ -f $E/ManyRx/$t.json ]; then echo "== skip $t (done)"; return; fi
  ready; echo "== $(date) run $t"
  $PYQ pilot/small_run23.py $C --workdir $E/ManyRx $(args $1 $2) --round $2 || echo "== FAIL $t"
}
for m in B1 B3; do run $m 0; done
# fold-0 stop rule (B0's fold 0 from q1205_04_exp80w_b)
$PYQ - "$E/ManyRx" > $E/fold0_rule_c.txt <<'PYEOF'
import json, os, sys
d = sys.argv[1]
T = {"B0": "smallT_ManyRx_d64_noaug_r0_s2023", "B1": "smallT_ManyRx_d64_noaug_lsca_r0_s2023",
     "B3": "smallP_ManyRx_d64_noaug_osup_pk9sr1-10_lsca_r0_s2023"}
acc = {}
for m, t in T.items():
    p = os.path.join(d, t + ".json")
    if os.path.exists(p):
        c = json.load(open(p))["res"]["r0_s2023"]["cond"]
        acc[m] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
stop = [m for m in ("B1", "B3") if m not in acc or ("B0" in acc and acc[m][0] <= acc["B0"][0] - 3.0 and acc[m][1] <= acc["B0"][1] - 3.0)]
if "B0" not in acc:
    stop = ["B1", "B3"]
print("fold0 " + " ".join(f"{m} {v[0]:.2f}/{v[1]:.2f}" for m, v in acc.items()))
print("STOP " + " ".join(stop))
PYEOF
cat $E/fold0_rule_c.txt
STOP=$(grep '^STOP' $E/fold0_rule_c.txt | cut -c6-)
for r in 1 2 3; do
  for m in B1 B3; do
    case " $STOP " in *" $m "*) echo "== $m stopped by the fold-0 rule: fold $r not run";; *) run $m $r;; esac
  done
done
echo "== $(date) EXP80W_C_DONE"
