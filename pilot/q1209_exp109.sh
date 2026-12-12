#!/bin/bash
# 2026-12-09 (experiment 109, registered in 千问实验记录.md before running; user "可以"): M6c = M6 with the coverage-matched
# removal strength (cfob3.py; small_run28.py / wifirffi_run9.py --cfob --cfob_cov auto) on B2, and the diagnostic M6z
# (--cfob_cov zero: M6's branch, the window not derotated). Waits until experiment 108's stage script has ended.
# A  WiSig ManySig seeds 2023, 2024, 2025: M6c with the fold-0 rule against the original B2 of the same fold (CRD lower by
#    > 2 or CR lower by > 1: that seed's folds 1-3 are not run); M6z on all 4 folds (a diagnostic: no stop rule).
# B  WiFi_RFFI wired 20240517, authors' protocol: M6c, 5 training receivers x 5 seeds (M2 3-20, as experiments 87 / 102).
# C  WiSig ManyRx seeds 2023, 2024, 2025: M6c with the fold-0 rule; M6z on fold 0 only.
# M2 strengths from experiment 86's table. One job at a time. Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1209_exp109.sh > runs/exp109/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp109 queued; waiting for experiment 108's stage script to end"
while pgrep -f "pilot/q1209_exp108.sh" > /dev/null; do sleep 60; done
echo "== $(date) exp109 start"
md5sum pilot/q1209_exp109.sh pilot/small_run28.py pilot/wifirffi_run9.py pilot/cfob3.py pilot/cfo_shrink.py pilot/dmc_h.py pilot/small_run25.py
[ "$(md5sum pilot/small_run28.py | cut -c1-8)" = 0dd2fadf ] || { echo "== small_run28.py is not 0dd2fadf: stop"; exit 1; }
[ "$(md5sum pilot/wifirffi_run9.py | cut -c1-8)" = 266c0427 ] || { echo "== wifirffi_run9.py is not 266c0427: stop"; exit 1; }
[ "$(md5sum pilot/cfob3.py | cut -c1-8)" = d1e8c510 ] || { echo "== cfob3.py is not d1e8c510: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
[ "$(md5sum pilot/dmc_h.py | cut -c1-8)" = e2035d8f ] || { echo "== dmc_h.py is not e2035d8f: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp109
DW=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz; MW=129ec7edd54ad38bd1dd64ad39a749bb
mkdir -p $O/wifi
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wisig_one_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/diag" > /dev/null; do sleep 60; done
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
tagof() {  # $1 dataset, $2 seed, $3 fold, $4 suffix ("" = original B2, cfobc, cfobz)
  local r=($(rng $1 $2 $3)) t="smallP_$1_d64_noaug_osup_pk9sr"
  t="${t}${r[0]}-${r[1]}"; [ -n "$4" ] && t="${t}_$4"
  echo "${t}_r$3_s$2"
}
b2f0() {  # $1 dataset, $2 seed -> the original B2's fold-0 json (or "CR,CRD" where only the summary's numbers are at hand)
  case "$1:$2" in
    ManySig:2023) echo "$R/runs/exp104/ManySig_s2023/$(tagof $1 $2 0 '').json";;
    ManyRx:2024) echo "$R/runs/exp104/ManyRx_s2024/$(tagof $1 $2 0 '').json";;
    ManyRx:2023) echo "96.10,95.03";;   # experiment 93's summary (exp93_summary.md)
    *) echo "$R/runs/exp107/$1_s$2/$(tagof $1 $2 0 '').json";;
  esac
}
run() {  # $1 dataset, $2 seed, $3 fold, $4 auto|zero
  local r=($(rng $1 $2 $3)) sfx wd=$O/$1_s$2 t
  [ $4 = auto ] && sfx=cfobc || sfx=cfobz
  t=$(tagof $1 $2 $3 $sfx); mkdir -p $wd
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/small_run28.py --code $IB --dataset $1 --shift_aug 0 --warmup 200 --seed $2 --arm P --orbit_loss sup --phs_min ${r[0]} --phs_max ${r[1]} --cfob --cfob_cov $4 --workdir $wd --round $3 > $wd/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "exp109 removal|eval seen_same|Error|Traceback" $wd/$t.log | cut -c1-200
}
group() {  # $1 dataset, $2 seed, $3 all|f0 (folds of the diagnostic M6z)
  local rc
  run $1 $2 0 auto; run $1 $2 0 zero
  $PYQ - "$O/$1_s$2/$(tagof $1 $2 0 cfobc).json" "$(b2f0 $1 $2)" <<'PY'
import json, os, re, sys
acc = lambda p: {c: list(json.load(open(p))["res"].values())[0]["cond"][c]["overall"]["all"] for c in ("CR", "CRD")}
if not os.path.exists(sys.argv[1]):
    print("fold-0 check: the M6c run left no json")
    raise SystemExit(3)
if os.path.exists(sys.argv[2]):
    p = acc(sys.argv[2])
elif re.fullmatch(r"[0-9.]+,[0-9.]+", sys.argv[2]):
    p = dict(zip(("CR", "CRD"), (float(v) for v in sys.argv[2].split(","))))
else:
    print("fold-0 check: the original B2's json is missing:", sys.argv[2])
    raise SystemExit(2)
m = acc(sys.argv[1])
bad = m["CRD"] < p["CRD"] - 2 or m["CR"] < p["CR"] - 1
print("fold-0 check B2 + M6c vs original B2:", {c: (round(m[c], 2), round(p[c], 2)) for c in ("CR", "CRD")}, "fail" if bad else "pass")
raise SystemExit(1 if bad else 0)
PY
  rc=$?
  if [ $rc = 0 ]; then for k in 1 2 3; do run $1 $2 $k auto; done
  elif [ $rc = 1 ]; then echo "== $(date) FOLD0 FAILED: $1 $2 B2 + M6c, folds 1-3 not run"
  else echo "== $(date) FOLD0 CHECK DID NOT RUN (code $rc): $1 $2 B2 + M6c, folds 1-3 not run"; fi
  [ $3 = all ] && for k in 1 2 3; do run $1 $2 $k zero; done
  echo "== $(date) $1 $2 done"
}
wifi() {  # $1 training receiver, $2 seed
  local t="x9w_P_tr$1_pk9sr3-20_osup_cfobc_s$2"
  [ -f "$O/wifi/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run9.py --data $DW --data_md5 $MW --tag_prefix x9w --workdir $O/wifi --arm P --train_rx $1 --seed $2 --cfob --cfob_cov auto > $O/wifi/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "mean over the|Error|Traceback" $O/wifi/$t.log | cut -c1-160
}
for g in "ManySig 2023" "ManySig 2024" "ManySig 2025" "ManyRx 2023" "ManyRx 2024" "ManyRx 2025"; do   # the references exist
  set -- $g; b=$(b2f0 $1 $2)
  case "$b" in *.json) [ -f "$b" ] || { echo "== the original B2's fold-0 json is missing: $b: stop"; exit 1; };; esac
done
for s in 2023 2024 2025; do group ManySig $s all; done
echo "== $(date) A done"
for r in 1 2 3 4 5; do for s in 0 1 2 3 4; do wifi $r $s; done; done
echo "== $(date) B done"
for s in 2023 2024 2025; do group ManyRx $s f0; done
echo "== $(date) EXP109_DONE"
