#!/bin/bash
# 2026-12-10 (experiment 112, registered in 千问实验记录.md before the data were opened): blind test of the frozen main
# model (B2 raw input + M7) on the two untouched WiFi_RFFI scenarios, office NLOS 20240611 and office moving 20240617.
# Blocks: cn = corridor 20251109 trained, tested on 20240611 (8 devices: 1, 6, 7, 8, 9, 12, 13, 14; authors' Fig. 25);
#         cm = corridor trained, tested on 20240617; wn = 20240611 same scenario (10 devices: 1, 2, 3, 6, 7, 8, 9, 12, 13, 14);
#         wm = 20240617 same scenario. Single receiver training, 5 seeds x 5 training receivers.
# Stage 1, ours (wifirffi_run10.py): B2 raw with --m7 (B2 and B2 + M7), B0 raw with --m7 (B0 and B0 + M7), B2 with CFO
#   removal only. Stage 2, external baselines (wifirffi_bl2.py, settings of experiment 106): FAN, WaveMLP, ASKNet, IB-RFF
#   (alpha 0.01, from the FAN model of the same receiver and seed). One job at a time. Nothing is deleted or overwritten.
# The stage log shows run names and errors only, no accuracies.
# Start: mkdir -p runs/exp112 && nohup bash pilot/q1210_exp112.sh > runs/exp112/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp112 start"
md5sum pilot/q1210_exp112.sh
chk() { [ "$(md5sum "$1" | cut -c1-8)" = "$2" ] || { echo "== $1 is not $2: stop"; exit 1; }; }
chk pilot/wifirffi_run10.py 025a24e4; chk pilot/m7_inv.py 11140225; chk pilot/small_run28.py 0dd2fadf; chk pilot/cfob3.py d1e8c510
chk pilot/wifirffi_bl2.py 3dfc650d; chk pilot/small_run25.py 90f80274; chk pilot/cfo_shrink.py 2ade8716
PYQ=$R/env/qwen/bin/python; PYB=$R/env/rffi/bin/python; O=$R/runs/exp112
IB=$R/baselines/train/IB-RFF; WM=$R/baselines/train/WaveMLP-RFF; AK=$R/baselines/train/ASKNet-RFF/WiSig
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18
DN=$R/data/wifi_rffi/wifirffi_20240611_w256_first500.npz; MN=c28cfd075a776710d328ccff3dbded0d
DM=$R/data/wifi_rffi/wifirffi_20240617_w256_first500.npz; MM=abc74207424bf893625a8dee5e46814e
[ "$(md5sum "$DC" | cut -c1-32)" = $MC ] || { echo "== corridor data md5 differs: stop"; exit 1; }
[ "$(md5sum "$DN" | cut -c1-32)" = $MN ] || { echo "== 20240611 data md5 differs: stop"; exit 1; }
[ "$(md5sum "$DM" | cut -c1-32)" = $MM ] || { echo "== 20240617 data md5 differs: stop"; exit 1; }
mkdir -p $O/cn $O/cm $O/wn $O/wm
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
blk_args() {  # $1 block -> data arguments
  case $1 in
    cn) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DN --extra_md5 $MN";;
    cm) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DM --extra_md5 $MM";;
    wn) echo "--data $DN --data_md5 $MN --devs 1,2,3,6,7,8,9,12,13,14";;
    wm) echo "--data $DM --data_md5 $MM --devs 1,2,3,6,7,8,9,12,13,14";;
  esac
}
ours() {  # $1 block, $2 arm T|P, $3 raw|cfr, $4 training receiver, $5 seed
  local b=$1 arm=$2 kind=$3 r=$4 s=$5 wd=$O/$1 t extra=""
  t="${b}_${arm}_tr${r}"; [ $arm = P ] && t="${t}_pk9sr3-20_osup"
  case $kind in raw) extra="--m7";; cfr) t="${t}_cfr"; extra="--cfo_remove";; esac
  t="${t}_s${s}"
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run10.py $(blk_args $b) --tag_prefix $b --workdir $wd --arm $arm --train_rx $r --seed $s $extra > $wd/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "Error|Traceback" $wd/$t.log | cut -c1-160
}
bl() {  # $1 block, $2 fan|wavemlp|asknet|ibrff, $3 training receiver, $4 seed
  local b=$1 m=$2 r=$3 s=$4 wd=$O/$1 pre=${1}bl code t extra=""
  case $m in fan|ibrff) code=$IB;; wavemlp) code=$WM;; asknet) code=$AK;; esac
  if [ $m = ibrff ]; then
    t="${pre}_ibrff_tr${r}_a0.01_s${s}"; extra="--alpha 0.01 --stage1 $wd/weights/${pre}_fan_tr${r}_s${s}.pth"
    [ -f "$wd/weights/${pre}_fan_tr${r}_s${s}.pth" ] || { echo "== no FAN stage 1 for $t: skip"; return; }
  else
    t="${pre}_${m}_tr${r}_s${s}"
  fi
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYB pilot/wifirffi_bl2.py $(blk_args $b) --tag_prefix $pre --workdir $wd --model $m --code $code --train_rx $r --seed $s $extra > $wd/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "Error|Traceback" $wd/$t.log | cut -c1-160
}
pack() {  # $1 archive name, $2 glob of json files under runs/exp112
  ( cd $R/runs && [ ! -e "$1" ] && tar czf "$1" $(ls exp112/*/$2 2>/dev/null) $(ls exp112/*/probs_$3 2>/dev/null) && ls -l "$1" && md5sum "$1" )
}
for b in cn cm wn wm; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    ours $b P raw $r $s; ours $b T raw $r $s; ours $b P cfr $r $s
  done; done
  echo "== $(date) block $b: our models done ($(ls $O/$b/${b}_[PT]_*.json 2>/dev/null | wc -l) of 75 result files)"
done
echo "== $(date) EXP112_OURS_DONE"
pack exp112_ours.tar.gz "??_[PT]_*.json" "??_[PT]_*.npz"
for b in cn cm wn wm; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    bl $b fan $r $s; bl $b wavemlp $r $s; bl $b asknet $r $s; bl $b ibrff $r $s
  done; done
  echo "== $(date) block $b: baselines done ($(ls $O/$b/${b}bl_*.json 2>/dev/null | wc -l) of 100 result files)"
done
pack exp112_baselines.tar.gz "??bl_*.json" "??bl_*.npz"
echo "== $(date) EXP112_DONE"
