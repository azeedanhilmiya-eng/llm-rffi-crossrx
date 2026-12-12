#!/bin/bash
# 2026-12-10 (experiment 112 amendment, recorded in 千问实验记录.md before any result was opened): fill in the runs of
# experiment 112 that stopped on "split overlap" (training receiver 1 of 20240611, training receiver 4 of 20240617: their
# cell dev6 has 458 packets, and the authors' expressions give the validation and test parts one common packet).
# Waits until pilot/q1210_exp112.sh has finished, then runs every run of experiment 112 that has no result file, with
# wifirffi_run11.py / wifirffi_bl3.py (= run10 / bl2 plus dropping that packet from the training receiver's own test
# part; identical splits wherever there is no overlap). Logs go to <tag>.fill.log (the failed runs' logs are kept).
# Nothing is deleted or overwritten. The log shows run names and errors only, no accuracies.
# Start: nohup bash pilot/q1210_exp112b.sh > runs/exp112/stage_fill.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp112 fill: waiting for pilot/q1210_exp112.sh to finish"
while pgrep -f "pilot/q1210_exp112[.]sh" > /dev/null; do sleep 120; done
echo "== $(date) exp112 fill start"
md5sum pilot/q1210_exp112b.sh
chk() { [ "$(md5sum "$1" | cut -c1-8)" = "$2" ] || { echo "== $1 is not $2: stop"; exit 1; }; }
chk pilot/wifirffi_run11.py 9c87930f; chk pilot/wifirffi_bl3.py 1bfa4b8c; chk pilot/m7_inv.py 11140225; chk pilot/small_run28.py 0dd2fadf
chk pilot/cfob3.py d1e8c510; chk pilot/small_run25.py 90f80274; chk pilot/cfo_shrink.py 2ade8716
PYQ=$R/env/qwen/bin/python; PYB=$R/env/rffi/bin/python; O=$R/runs/exp112
IB=$R/baselines/train/IB-RFF; WM=$R/baselines/train/WaveMLP-RFF; AK=$R/baselines/train/ASKNet-RFF/WiSig
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18
DN=$R/data/wifi_rffi/wifirffi_20240611_w256_first500.npz; MN=c28cfd075a776710d328ccff3dbded0d
DM=$R/data/wifi_rffi/wifirffi_20240617_w256_first500.npz; MM=abc74207424bf893625a8dee5e46814e
DONE=$O/fill_done.txt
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
blk_args() {
  case $1 in
    cn) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DN --extra_md5 $MN";;
    cm) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DM --extra_md5 $MM";;
    wn) echo "--data $DN --data_md5 $MN --devs 1,2,3,6,7,8,9,12,13,14";;
    wm) echo "--data $DM --data_md5 $MM --devs 1,2,3,6,7,8,9,12,13,14";;
  esac
}
ours() {
  local b=$1 arm=$2 kind=$3 r=$4 s=$5 wd=$O/$1 t extra=""
  t="${b}_${arm}_tr${r}"; [ $arm = P ] && t="${t}_pk9sr3-20_osup"
  case $kind in raw) extra="--m7";; cfr) t="${t}_cfr"; extra="--cfo_remove";; esac
  t="${t}_s${s}"
  [ -f "$wd/$t.json" ] && return
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run11.py $(blk_args $b) --tag_prefix $b --workdir $wd --arm $arm --train_rx $r --seed $s $extra > $wd/$t.fill.log 2>&1 || echo "== FAIL $t"
  grep -E "Error|Traceback" $wd/$t.fill.log | cut -c1-160
  [ -f "$wd/$t.json" ] && echo "$b/$t" >> $DONE
}
bl() {
  local b=$1 m=$2 r=$3 s=$4 wd=$O/$1 pre=${1}bl code t extra=""
  case $m in fan|ibrff) code=$IB;; wavemlp) code=$WM;; asknet) code=$AK;; esac
  if [ $m = ibrff ]; then
    t="${pre}_ibrff_tr${r}_a0.01_s${s}"; extra="--alpha 0.01 --stage1 $wd/weights/${pre}_fan_tr${r}_s${s}.pth"
    [ -f "$wd/$t.json" ] && return
    [ -f "$wd/weights/${pre}_fan_tr${r}_s${s}.pth" ] || { echo "== no FAN stage 1 for $t: skip"; return; }
  else
    t="${pre}_${m}_tr${r}_s${s}"
    [ -f "$wd/$t.json" ] && return
  fi
  ready; echo "== $(date) run $t"
  $PYB pilot/wifirffi_bl3.py $(blk_args $b) --tag_prefix $pre --workdir $wd --model $m --code $code --train_rx $r --seed $s $extra > $wd/$t.fill.log 2>&1 || echo "== FAIL $t"
  grep -E "Error|Traceback" $wd/$t.fill.log | cut -c1-160
  [ -f "$wd/$t.json" ] && echo "$b/$t" >> $DONE
}
for b in cn cm wn wm; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    ours $b P raw $r $s; ours $b T raw $r $s; ours $b P cfr $r $s
  done; done
done
echo "== $(date) fill: our models done"
for b in cn cm wn wm; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    bl $b fan $r $s; bl $b wavemlp $r $s; bl $b asknet $r $s; bl $b ibrff $r $s
  done; done
done
for b in cn cm wn wm; do
  echo "== block $b: ours $(ls $O/$b/${b}_[PT]_*.json 2>/dev/null | wc -l) of 75, baselines $(ls $O/$b/${b}bl_*.json 2>/dev/null | wc -l) of 100"
done
( cd $R/runs && [ -f exp112/fill_done.txt ] && [ ! -e exp112_fill.tar.gz ] && tar czf exp112_fill.tar.gz $(sed 's#^\(.*\)/\(.*\)$#exp112/\1/\2.json exp112/\1/probs_\2.npz#' exp112/fill_done.txt) 2>/dev/null; ls -l exp112_fill.tar.gz 2>/dev/null && md5sum exp112_fill.tar.gz )
echo "== $(date) EXP112_FILL_DONE"
