#!/bin/bash
# 2026-12-09 (experiment 108, registered in 千问实验记录.md before running; user "去做吧"): does the sign of (CFO removal - raw
# input) follow the training coverage of the CFO drift? Same data; only the training receivers change. B2 (arm P) everywhere.
# W  WiFi_RFFI (wifirffi_run8.py b29125ff; M2 3-20 as experiments 87 / 106): wired 20240517, corridor 20251109, office 20240609.
#    "one": the authors' protocol (one training receiver), raw and CFO removal, 5 receivers x 5 seeds (raw repeats
#    experiments 87 / 106 with the same code path: a check). "four": four training receivers, each 1/4 of its training /
#    validation part (same total), the fifth tested; raw and CFO removal; 5 held-out receivers x 5 seeds.
# S  WiSig ManySig seed 2023 (wisig_one_run.py 6ea57a2e around small_run25.py 90f80274; experiment 86's M2 strengths):
#    ONE training receiver of each fold (each of the 9 in turn), CR / CRD of the fold; raw and CFO removal. The 9-receiver
#    results exist (experiment 104 raw, experiment 107 CFO removal).
# Order: wired, WiSig, corridor, office. No fold-0 stop rule (a diagnostic, not a module test). One job at a time.
# Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1209_exp108.sh > runs/exp108/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp108 start"
md5sum pilot/q1209_exp108.sh pilot/wifirffi_run8.py pilot/wisig_one_run.py pilot/small_run25.py
[ "$(md5sum pilot/wifirffi_run8.py | cut -c1-8)" = b29125ff ] || { echo "== wifirffi_run8.py is not b29125ff: stop"; exit 1; }
[ "$(md5sum pilot/wisig_one_run.py | cut -c1-8)" = 6ea57a2e ] || { echo "== wisig_one_run.py is not 6ea57a2e: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; O=$R/runs/exp108
DW=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz; MW=129ec7edd54ad38bd1dd64ad39a749bb
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18
DO=$R/data/wifi_rffi/wifirffi_20240609_w256_first500.npz; MO=2671c5ccda48df0596b9add6153b4f54
mkdir -p $O/wifi $O/wisig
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
wifi() {  # $1 wired|corridor|office, $2 one|four, $3 raw|cfr, $4 receiver (one: the training one; four: the held-out one), $5 seed
  local sc=$1 mode=$2 kind=$3 r=$4 s=$5 data md devs pre t rx v extra
  case $sc in
    wired) data=$DW; md=$MW; devs=4,5,6,7,8,10,11,12,13,14; pre=x8w;;
    corridor) data=$DC; md=$MC; devs=1,6,7,8,9,12,13,14; pre=x8c;;
    office) data=$DO; md=$MO; devs=1,2,3,6,7,8,9,12,13,14; pre=x8o;;
  esac
  if [ $mode = four ]; then
    rx=""; for v in 1 2 3 4 5; do [ $v != $r ] && rx="$rx,$v"; done; rx=${rx#,}
    extra="--train_rxs $rx"; t="${pre}_P_trs${rx//,/}"
  else
    extra="--train_rx $r"; t="${pre}_P_tr${r}"
  fi
  t="${t}_pk9sr3-20_osup"
  [ $kind = cfr ] && { extra="$extra --cfo_remove"; t="${t}_cfr"; }
  t="${t}_s${s}"
  [ -f "$O/wifi/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run8.py --data $data --data_md5 $md --devs $devs --tag_prefix $pre --workdir $O/wifi --arm P --seed $s $extra > $O/wifi/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "mean over the|Error|Traceback" $O/wifi/$t.log | cut -c1-160
}
wisig() {  # $1 fold, $2 index of the single training receiver (0..8), $3 raw|cfr; ManySig 2023: experiment 86's delta 5 20 20 5
  local k=$1 i=$2 kind=$3 lo hi wd t pre=""
  case $k in 0|3) lo=1; hi=5;; 1|2) lo=3; hi=20;; esac
  wd=$O/wisig/ManySig_s2023_one${i}_$kind; mkdir -p $wd
  t="smallP_ManySig_d64_noaug_osup_pk9sr${lo}-${hi}_r${k}_s2023"
  [ $kind = cfr ] && pre="--cfo_remove"
  [ -f "$wd/$t.json" ] && { echo "== skip one${i}_$kind $t"; return; }
  ready; echo "== $(date) run one${i}_$kind $t"
  $PYQ pilot/wisig_one_run.py --one_rx $i $pre --code $IB --dataset ManySig --shift_aug 0 --warmup 200 --seed 2023 --arm P --orbit_loss sup --phs_min $lo --phs_max $hi --workdir $wd --round $k > $wd/$t.log 2>&1 || echo "== FAIL one${i}_$kind $t"
  grep -E "wisig_one_run\] check|eval seen_same|Error|Traceback" $wd/$t.log | cut -c1-200
}
wblock() {  # $1 scenario: four-receiver runs first, then the authors' one-receiver protocol
  for r in 1 2 3 4 5; do for s in 0 1 2 3 4; do wifi $1 four raw $r $s; wifi $1 four cfr $r $s; done; done
  for r in 1 2 3 4 5; do for s in 0 1 2 3 4; do wifi $1 one raw $r $s; wifi $1 one cfr $r $s; done; done
  echo "== $(date) W $1 done"
}
wblock wired
for k in 0 1 2 3; do for i in 0 1 2 3 4 5 6 7 8; do wisig $k $i raw; wisig $k $i cfr; done; done
echo "== $(date) S done"
wblock corridor
wblock office
echo "== $(date) EXP108_DONE"
