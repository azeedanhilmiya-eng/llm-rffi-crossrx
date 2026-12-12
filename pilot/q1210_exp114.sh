#!/bin/bash
# 2026-12-10 (experiment 114, pre-registered in 千问实验记录.md before code or computation):
# Structural & invariant-path upgrade: B2' (energy-floored token gate + oct8 phase orbit + copy-0 self-distillation + ls 0.05 + wd 1e-4)
# and M7' (shrinkage CFO derotation + noise-floored band-SNR weighting + WCCN-LDA + counterfactual CFO-stability fusion u(x)).
# Stage 0: 20-step smoke tests (WiSig + WiFi_RFFI with --extra_list) running all registered self-checks.
# Stage 1: WiSig ManyRx seed 2023 (B2e and B2', fold-0 stop rule vs B2 96.10/95.03 - 1.0) & ManySig seed 2023 (B2', fold-0 stop vs 94.11/91.14 - 1.5).
# Stage 2: WiFi_RFFI all 5 scenarios (wn, wm, corr+3 cross-scenes, wired, los) x 5 train_rx x 5 seeds = 125 runs (~25-30 min).
# Nothing is overwritten or deleted; completed runs are skipped on restart.
# Start: mkdir -p runs/exp114 && nohup bash pilot/q1210_exp114.sh > runs/exp114/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp114 start"
md5sum pilot/q1210_exp114.sh
chk() { [ "$(md5sum "$1" | cut -c1-8)" = "$2" ] || { echo "== $1 is not $2: stop"; exit 1; }; }
chk pilot/m7_inv2.py 388b94fc
chk pilot/small_run30.py 33b2adb0
chk pilot/wifirffi_run12.py e364781d
chk pilot/exp80_modules2.py b81385da
chk pilot/small_run25.py 90f80274
chk pilot/cfo_shrink.py 2ade8716

PYQ=$R/env/qwen/bin/python
IB=$R/baselines/train/IB-RFF
O=$R/runs/exp114
DW=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz; MW=129ec7edd54ad38bd1dd64ad39a749bb
DL=$R/data/wifi_rffi/wifirffi_20240609_w256_first500.npz; ML=2671c5ccda48df0596b9add6153b4f54
DN=$R/data/wifi_rffi/wifirffi_20240611_w256_first500.npz; MN=c28cfd075a776710d328ccff3dbded0d
DM=$R/data/wifi_rffi/wifirffi_20240617_w256_first500.npz; MM=abc74207424bf893625a8dee5e46814e
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18

for pair in "$DW:$MW" "$DL:$ML" "$DN:$MN" "$DM:$MM" "$DC:$MC"; do
  f="${pair%%:*}"; m="${pair##*:}"
  [ "$(md5sum "$f" | cut -c1-32)" = "$m" ] || { echo "== $f md5 differs: stop"; exit 1; }
done

mkdir -p $O/smoke $O/ManyRx $O/ManySig $O/wn $O/wm $O/corr $O/wired $O/los

ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wisig_one_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/shen_lora|pilot/diag" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 18000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}

delta() {
  local -a v
  case "$1:$2" in
    ManyRx:2023) v=(10 40 20 20);;
    ManySig:2023) v=(5 20 20 5);;
  esac
  echo "${v[$3]}"
}
rng() { case $(delta $1 $2 $3) in 5) echo "1 5";; 10) echo "1 10";; 20) echo "3 20";; 40) echo "6 40";; 80) echo "12 80";; esac; }

# ---------------------------------------------------------------- Stage 0: Smoke tests (20 steps each)
ready
if [ ! -f $O/smoke/smallP_ManySig_d64_noaug_osup_reg_pk9sr1-5_ef5_oct8_sd5_r0_s2023.json ]; then
  echo "== $(date) smoke WiSig B2' + M7'"
  $PYQ pilot/small_run30.py --code $IB --dataset ManySig --shift_aug 0 --warmup 200 --seed 2023 --round 0 \
    --arm P --orbit_loss sup --phs_min 1 --phs_max 5 --efloor 0.05 --orb_eval oct8 --orbit_sd 0.5 --label_smooth 0.05 --wd 1e-4 --m7v2 \
    --max_steps 20 --workdir $O/smoke > $O/smoke/wisig.log 2>&1 || { echo "== FAIL smoke WiSig"; tail -n 30 $O/smoke/wisig.log; exit 1; }
  grep -E "exp114|eval " $O/smoke/wisig.log | cut -c1-180
fi
ready
if [ ! -f $O/smoke/sm_P_tr1_pk9sr3-20_osup_reg_ef5_oct8_sd5_ms20_s0.json ]; then
  echo "== $(date) smoke WiFi_RFFI B2' + M7' + extra_list"
  $PYQ pilot/wifirffi_run12.py --data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 \
    --extra_list "los:$DL:2671c5cc,nlos:$DN:c28cfd07,mov:$DM:abc74207" \
    --tag_prefix sm --workdir $O/smoke --arm P --train_rx 1 --seed 0 \
    --efloor 0.05 --orb_eval oct8 --orbit_sd 0.5 --label_smooth 0.05 --wd 1e-4 --m7v2 --max_steps 20 \
    > $O/smoke/wifi.log 2>&1 || { echo "== FAIL smoke WiFi_RFFI"; tail -n 30 $O/smoke/wifi.log; exit 1; }
  grep -E "mean over|WIFIRFFI_DONE" $O/smoke/wifi.log | cut -c1-180
fi
echo "== $(date) EXP114_SMOKE_OK"

# ---------------------------------------------------------------- Stage 1: WiSig (ManyRx & ManySig, seed 2023)
run_wisig() {  # $1 ds, $2 kind (b2e|b2p), $3 fold
  local ds=$1 kind=$2 r=$3
  local rr=($(rng $ds 2023 $r))
  local wd=$O/$ds extra="" tag=""
  if [ "$kind" = b2e ]; then
    extra="--efloor 0.05 --m7v2"
    tag="smallP_${ds}_d64_noaug_osup_pk9sr${rr[0]}-${rr[1]}_ef5_r${r}_s2023"
  else
    extra="--efloor 0.05 --orb_eval oct8 --orbit_sd 0.5 --label_smooth 0.05 --wd 1e-4 --m7v2"
    tag="smallP_${ds}_d64_noaug_osup_reg_pk9sr${rr[0]}-${rr[1]}_ef5_oct8_sd5_r${r}_s2023"
  fi
  [ -f "$wd/$tag.json" ] && { echo "== skip $tag"; return 0; }
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run30.py --code $IB --dataset $ds --shift_aug 0 --warmup 200 --seed 2023 --round $r \
    --arm P --orbit_loss sup --phs_min ${rr[0]} --phs_max ${rr[1]} $extra --workdir $wd > "$wd/$tag.log" 2>&1 || { echo "== FAIL $tag"; grep -E "Error|Traceback" "$wd/$tag.log" | tail -n 5; return 1; }
  grep -E "eval |exp114 self-check" "$wd/$tag.log" | cut -c1-180
}

# Fold 0 of ManyRx: B2e and B2'
run_wisig ManyRx b2e 0
run_wisig ManyRx b2p 0

check_f0() {  # $1 json_path, $2 min_cr, $3 min_crd -> prints go|stop
  $PYQ - "$1" "$2" "$3" << 'PYEOF'
import json, os, sys
p, mcr, mcrd = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
if not os.path.exists(p):
    print("stop")
else:
    j = json.load(open(p))
    c = list(j["res"].values())[0]["cond"]
    cr, crd = c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]
    print("go" if (cr >= mcr and crd >= mcrd) else "stop")
PYEOF
}

dec_rx_e=$(check_f0 "$O/ManyRx/smallP_ManyRx_d64_noaug_osup_pk9sr1-10_ef5_r0_s2023.json" 95.10 94.03)
dec_rx_p=$(check_f0 "$O/ManyRx/smallP_ManyRx_d64_noaug_osup_reg_pk9sr1-10_ef5_oct8_sd5_r0_s2023.json" 95.10 94.03)
echo "== $(date) ManyRx fold-0 rule: b2e=$dec_rx_e b2p=$dec_rx_p"

if [ "$dec_rx_e" = go ]; then
  for r in 1 2 3; do run_wisig ManyRx b2e $r; done
fi
if [ "$dec_rx_p" = go ]; then
  for r in 1 2 3; do run_wisig ManyRx b2p $r; done
fi

# ManySig: B2' (fold 0 check vs 94.11/91.14 - 1.5 -> 92.61/89.64)
run_wisig ManySig b2p 0
dec_sig_p=$(check_f0 "$O/ManySig/smallP_ManySig_d64_noaug_osup_reg_pk9sr1-5_ef5_oct8_sd5_r0_s2023.json" 92.61 89.64)
echo "== $(date) ManySig fold-0 rule: b2p=$dec_sig_p"
if [ "$dec_sig_p" = go ]; then
  for r in 1 2 3; do run_wisig ManySig b2p $r; done
fi

( cd $R/runs && tar czf exp114_wisig.tar.gz exp114/ManyRx/*.json exp114/ManyRx/probs_*.npz exp114/ManySig/*.json exp114/ManySig/probs_*.npz exp114/smoke/*.json 2>/dev/null && ls -l exp114_wisig.tar.gz && md5sum exp114_wisig.tar.gz )
echo "== $(date) EXP114_WISIG_DONE"

# ---------------------------------------------------------------- Stage 2: WiFi_RFFI (5 scenarios x 25 runs = 125 runs)
blk_args() {
  case $1 in
    wn) echo "--data $DN --data_md5 $MN --devs 1,2,3,6,7,8,9,12,13,14";;
    wm) echo "--data $DM --data_md5 $MM --devs 1,2,3,6,7,8,9,12,13,14";;
    corr) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_list los:$DL:2671c5cc,nlos:$DN:c28cfd07,mov:$DM:abc74207";;
    wired) echo "--data $DW --data_md5 $MW --devs 4,5,6,7,8,10,11,12,13,14";;
    los) echo "--data $DL --data_md5 $ML --devs 1,2,3,6,7,8,9,12,13,14";;
  esac
}

run_wifi() {  # $1 blk, $2 train_rx, $3 seed
  local b=$1 r=$2 s=$3 wd=$O/$1
  local t="${b}_P_tr${r}_pk9sr3-20_osup_reg_ef5_oct8_sd5_s${s}"
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return 0; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run12.py $(blk_args $b) --tag_prefix $b --workdir $wd --arm P --train_rx $r --seed $s \
    --efloor 0.05 --orb_eval oct8 --orbit_sd 0.5 --label_smooth 0.05 --wd 1e-4 --m7v2 \
    > "$wd/$t.log" 2>&1 || { echo "== FAIL $t"; grep -E "Error|Traceback" "$wd/$t.log" | tail -n 5; }
}

for b in wn wm corr wired los; do
  for s in 0 1 2 3 4; do
    for r in 1 2 3 4 5; do
      run_wifi $b $r $s
    done
  done
  echo "== $(date) WiFi_RFFI block $b done ($(ls $O/$b/${b}_P_*.json 2>/dev/null | wc -l) of 25)"
done

( cd $R/runs && tar czf exp114_wifi.tar.gz exp114/wn/*.json exp114/wm/*.json exp114/corr/*.json exp114/wired/*.json exp114/los/*.json 2>/dev/null && ls -l exp114_wifi.tar.gz && md5sum exp114_wifi.tar.gz )
echo "== $(date) EXP114_DONE"
