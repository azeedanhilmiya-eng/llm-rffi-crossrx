#!/bin/bash
# 2026-12-10 (experiment 113, registered in 千问实验记录.md before any code): the main model's modules in Shen's LoRa backbone.
# S0 = Shen's method on the rebuilt +-250 kHz packets; S2 = S0 + M2 (shen_lora2.py --m2). hetero protocol, seeds 0 and 1.
# Order: unpack the outer ring (md5 checked, nothing overwritten) -> smoke (1 short epoch each, outputs in runs/exp113/smoke)
# -> S0 seed 0 -> S2 seed 0 -> registered rule: if S2 is >= 1.0 below S0 on the 15 unseen receivers (seed 0), S2 seed 1 is
# not run (L2 failed) -> S0 seed 1 -> S2 seed 1. M7 is computed later on the local machine from the saved softmax.
# The stage log shows run names, the rule's decision and errors, no accuracies. Nothing is deleted or overwritten.
# v2 (2026-12-10): the data checks skip macOS '._' metadata files (data/lora_spec holds them); otherwise = q1210_exp113.sh (a94cfa91).
# Start: mkdir -p runs/exp113 && nohup bash pilot/q1210_exp113v2.sh > runs/exp113/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
echo "== $(date) exp113 start"
md5sum pilot/q1210_exp113v2.sh
chk() { [ "$(md5sum "$1" | cut -c1-8)" = "$2" ] || { echo "== $1 is not $2: stop"; exit 1; }; }
chk pilot/shen_lora2.py 585c67e2; chk pilot/exp80_modules2.py b81385da
PY=$R/env/qwen/bin/python; O=$R/runs/exp113; SPEC=$R/data/lora_spec; RING=$R/data/lora_ring
[ "$(ls $SPEC | grep -v '^\._' | grep -cE '_(train|test)\.npy$')" = 25 ] || { echo "== data/lora_spec does not hold the 25 spectra: stop"; exit 1; }
if [ ! -e "$RING" ]; then
  [ "$(md5sum data/lora_ring.tar | cut -c1-32)" = c71fa55e55b4068be676057cd1420dfb ] || { echo "== lora_ring.tar md5 differs: stop"; exit 1; }
  tar xf data/lora_ring.tar -C data/ && echo "== $(date) unpacked data/lora_ring"
fi
[ "$(ls $RING | grep -v '^\._' | grep -cE '_ring\.npy$')" = 25 ] || { echo "== data/lora_ring does not hold the 25 rings: stop"; exit 1; }
mkdir -p $O/smoke
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wisig_one_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/shen_lora|pilot/diag" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 16000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
run() {  # $1 s0|m2, $2 seed, $3 outdir, extra arguments after
  local kind=$1 s=$2 wd=$3; shift 3
  local t="${kind}_hetero_s${s}" extra=""
  [ $kind = m2 ] && extra="--m2"
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return 0; }
  ready; echo "== $(date) run $t ($wd)"
  $PY pilot/shen_lora2.py --config hetero --seed $s $extra --spec $SPEC --ring $RING --outdir $wd "$@" > $wd/$t.log 2>&1 || { echo "== FAIL $t"; grep -E "Error|Traceback|failed" $wd/$t.log | cut -c1-200; return 1; }
  grep -E "self-check|failed" $wd/$t.log | cut -c1-160
}
run s0 0 $O/smoke --max_epochs 1 --max_batches 5 || exit 1
run m2 0 $O/smoke --max_epochs 1 --max_batches 5 || exit 1
echo "== $(date) smoke passed"
run s0 0 $O || exit 1
run m2 0 $O || exit 1
dec=$($PY - "$O" << 'PYEOF'
import json, sys
O = sys.argv[1]
un = lambda j: [r for r, a in j["acc"].items() if not a["train"]]
a, b = json.load(open(f"{O}/s0_hetero_s0.json")), json.load(open(f"{O}/m2_hetero_s0.json"))
assert len(un(a)) == 15 and un(a) == un(b)
d = sum(b["acc"][r]["single"] - a["acc"][r]["single"] for r in un(a)) / 15 * 100
print("stop" if d <= -1.0 else "go")
PYEOF
)
echo "== $(date) registered rule after seed 0: $dec"
run s0 1 $O || exit 1
if [ "$dec" = go ]; then run m2 1 $O || exit 1; else echo "== S2 seed 1 not run (L2 failed by the registered rule)"; fi
( cd $R/runs && [ ! -e exp113.tar.gz ] && tar czf exp113.tar.gz exp113/*.json exp113/probs_*.npz exp113/*.log exp113/smoke/*.json && ls -l exp113.tar.gz && md5sum exp113.tar.gz )
echo "== $(date) EXP113_DONE"
