#!/bin/bash
# 2026-12-09 (experiment 105, registered in 千问实验记录.md before running; user "趁这段时间去测一下我们的基线在这个数据集上的表现"):
# the four external baselines of our WiSig tables on WiFi_RFFI 20240517 under the authors' flat-fading protocol
# (wifirffi_bl.py imports each author's main.py; data and split as wifirffi_run6.py; nothing of ours added).
# 5 seeds x 5 training receivers: FAN, WaveMLP, ASKNet (25 each), then IB-RFF stage 2 from the FAN model of the same
# (receiver, seed) with alpha 0.004 / 0.008 / 0.01 / 0.08 (100). One job at a time. Nothing is deleted or overwritten.
# Start: nohup bash pilot/q1209_exp105.sh > runs/exp105/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp105 start"
md5sum pilot/q1209_exp105.sh pilot/wifirffi_bl.py baselines/train/IB-RFF/main.py baselines/train/WaveMLP-RFF/main.py baselines/train/ASKNet-RFF/WiSig/main.py
[ "$(md5sum pilot/wifirffi_bl.py | cut -c1-8)" = 7ad34289 ] || { echo "== wifirffi_bl.py is not 7ad34289: stop"; exit 1; }
PYB=$R/env/rffi/bin/python; O=$R/runs/exp105
IB=$R/baselines/train/IB-RFF; WM=$R/baselines/train/WaveMLP-RFF; AK=$R/baselines/train/ASKNet-RFF/WiSig
DATA=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz
mkdir -p $O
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
run() {  # $1 model, $2 training receiver, $3 seed, [$4 alpha for ibrff]
  local m=$1 r=$2 s=$3 al=$4 code t extra=""
  case $m in fan|ibrff) code=$IB;; wavemlp) code=$WM;; asknet) code=$AK;; esac
  if [ $m = ibrff ]; then
    t="wrbl_ibrff_tr${r}_a${al}_s${s}"; extra="--alpha $al --stage1 $O/weights/wrbl_fan_tr${r}_s${s}.pth"
    [ -f "$O/weights/wrbl_fan_tr${r}_s${s}.pth" ] || { echo "== no FAN stage 1 for $t: skip"; return; }
  else
    t="wrbl_${m}_tr${r}_s${s}"
  fi
  [ -f "$O/$t.json" ] && { echo "== skip $t"; return; }
  ready; echo "== $(date) run $t"
  $PYB pilot/wifirffi_bl.py --data $DATA --workdir $O --model $m --code $code --train_rx $r --seed $s $extra > $O/$t.log 2>&1 || echo "== FAIL $t"
  grep -E "mean over the 4|Error|Traceback" $O/$t.log | cut -c1-160
}
for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do run fan $r $s; run wavemlp $r $s; run asknet $r $s; done; done
echo "== $(date) FAN / WaveMLP / ASKNet done"
for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do for al in 0.004 0.008 0.01 0.08; do run ibrff $r $s $al; done; done; done
echo "== $(date) EXP105_DONE"
