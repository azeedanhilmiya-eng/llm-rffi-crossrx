#!/bin/bash
# 2026-12-09 (experiment 106, registered in 千问实验记录.md before running): held-out over-the-air scenarios of WiFi_RFFI with
# frozen models (nothing tuned on these data). Block C: corridor 20251109 (8 devices: 1, 6, 7, 8, 9, 12, 13, 14), single
# receiver training, tested on the other corridor receivers AND on every office 20240609 receiver (cross-scenario, cross-date).
# Block O: office 20240609 (10 devices: 1, 2, 3, 6, 7, 8, 9, 12, 13, 14), single receiver training, other office receivers.
# Ours (wifirffi_run7.py): B2 + M6t, B2 + M6, B0 + M6, B0 + M6t, B2, B0. Baselines (wifirffi_bl2.py): FAN, WaveMLP, ASKNet,
# IB-RFF (alpha 0.01, from the FAN model of the same receiver and seed). 5 seeds x 5 training receivers. One job at a time.
# Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1209_exp106.sh > runs/exp106/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp106 start"
md5sum pilot/q1209_exp106.sh pilot/wifirffi_run7.py pilot/wifirffi_bl2.py pilot/small_run27.py pilot/cfob2.py pilot/small_run25.py pilot/cfo_shrink.py
[ "$(md5sum pilot/wifirffi_run7.py | cut -c1-8)" = 937f3108 ] || { echo "== wifirffi_run7.py is not 937f3108: stop"; exit 1; }
[ "$(md5sum pilot/wifirffi_bl2.py | cut -c1-8)" = 3dfc650d ] || { echo "== wifirffi_bl2.py is not 3dfc650d: stop"; exit 1; }
[ "$(md5sum pilot/small_run27.py | cut -c1-8)" = d080f67c ] || { echo "== small_run27.py is not d080f67c: stop"; exit 1; }
[ "$(md5sum pilot/cfob2.py | cut -c1-8)" = 8ee83c76 ] || { echo "== cfob2.py is not 8ee83c76: stop"; exit 1; }
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/cfo_shrink.py | cut -c1-8)" = 2ade8716 ] || { echo "== cfo_shrink.py is not 2ade8716: stop"; exit 1; }
PYQ=$R/env/qwen/bin/python; PYB=$R/env/rffi/bin/python; O=$R/runs/exp106
IB=$R/baselines/train/IB-RFF; WM=$R/baselines/train/WaveMLP-RFF; AK=$R/baselines/train/ASKNet-RFF/WiSig
DO=$R/data/wifi_rffi/wifirffi_20240609_w256_first500.npz; MO=2671c5ccda48df0596b9add6153b4f54
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18
mkdir -p $O/corridor $O/office
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/diag" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
blk_args() {  # $1 C|O -> data arguments
  if [ $1 = C ]; then echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DO --extra_md5 $MO"
  else echo "--data $DO --data_md5 $MO --devs 1,2,3,6,7,8,9,12,13,14"; fi
}
ours() {  # $1 C|O, $2 arm T|P, $3 raw|m6|m6t, $4 training receiver, $5 seed
  local b=$1 arm=$2 kind=$3 r=$4 s=$5 wd pre t extra=""
  if [ $b = C ]; then wd=$O/corridor; pre=wc; else wd=$O/office; pre=wo; fi
  t="${pre}_${arm}_tr${r}"; [ $arm = P ] && t="${t}_pk9sr3-20_osup"
  case $kind in m6) t="${t}_cfob"; extra="--cfob";; m6t) t="${t}_cfobt5"; extra="--cfob --cfob_tail 0.05";; esac
  t="${t}_s${s}"
  [ -f "$wd/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYQ pilot/wifirffi_run7.py $(blk_args $b) --tag_prefix $pre --workdir $wd --arm $arm --train_rx $r --seed $s $extra > $wd/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "mean over the 4|Error|Traceback" $wd/$t.log | cut -c1-160
}
bl() {  # $1 C|O, $2 fan|wavemlp|asknet|ibrff, $3 training receiver, $4 seed
  local b=$1 m=$2 r=$3 s=$4 wd pre code t extra=""
  if [ $b = C ]; then wd=$O/corridor; pre=wcbl; else wd=$O/office; pre=wobl; fi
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
  grep -E "mean over the 4|Error|Traceback" $wd/$t.log | cut -c1-160
}
for b in C O; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    ours $b P m6t $r $s; ours $b P m6 $r $s; ours $b T m6 $r $s; ours $b T m6t $r $s; ours $b P raw $r $s; ours $b T raw $r $s
  done; done
  echo "== $(date) block $b: our models done"
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    bl $b fan $r $s; bl $b wavemlp $r $s; bl $b asknet $r $s; bl $b ibrff $r $s
  done; done
  echo "== $(date) block $b: baselines done"
done
echo "== $(date) EXP106_DONE"
