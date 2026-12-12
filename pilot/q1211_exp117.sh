#!/bin/bash
# 2026-12-11 (experiment 117, registered in 千问实验记录.md before this script): single pass (copy 0) of the main model's
# network on WiFi_RFFI (retrained with wifirffi_run13.py = wifirffi_run11.py + the copy-0 evaluation) and on LoRa
# (shen_lora3.py --eval_from the experiment-113 S2 weights, no training). LoRa first (two short evaluations), then WiFi_RFFI.
# Blocks (WiFi_RFFI, B2 + M7, 5 training receivers x 5 seeds): W wired 20240517, O office LOS 20240609, N office NLOS 20240611,
# M office moving 20240617, CL / CN / CM corridor 20251109 trained with --extra_data office LOS / NLOS / moving.
# One job at a time; nothing deleted or overwritten. The stage log shows run names and errors only, no accuracies.
# Start: mkdir runs/exp117 && nohup bash pilot/q1211_exp117.sh > runs/exp117/stage.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp117 start"
md5sum pilot/q1211_exp117.sh
chk() { [ "$(md5sum "$1" | cut -c1-8)" = "$2" ] || { echo "== $1 is not $2: stop"; exit 1; }; }
chk pilot/wifirffi_run13.py a07d6d99; chk pilot/shen_lora3.py c58d78fb; chk pilot/m7_inv.py 11140225; chk pilot/small_run28.py 0dd2fadf
chk pilot/small_run25.py 90f80274; chk pilot/cfob3.py d1e8c510; chk pilot/cfo_shrink.py 2ade8716; chk pilot/exp80_modules2.py b81385da
PY=$R/env/qwen/bin/python; O=$R/runs/exp117
DW=$R/data/wifi_rffi/wifirffi_20240517_w256_first500.npz; MW=129ec7edd54ad38bd1dd64ad39a749bb
DO=$R/data/wifi_rffi/wifirffi_20240609_w256_first500.npz; MO=2671c5ccda48df0596b9add6153b4f54
DC=$R/data/wifi_rffi/wifirffi_20251109_w256_first500.npz; MC=f8b197150d3b5cf30b2499f5c1fb0c18
DN=$R/data/wifi_rffi/wifirffi_20240611_w256_first500.npz; MN=c28cfd075a776710d328ccff3dbded0d
DM=$R/data/wifi_rffi/wifirffi_20240617_w256_first500.npz; MM=abc74207424bf893625a8dee5e46814e
for pair in "$DW $MW" "$DO $MO" "$DC $MC" "$DN $MN" "$DM $MM"; do
  set -- $pair; [ "$(md5sum "$1" | cut -c1-32)" = "$2" ] || { echo "== $1 md5 differs: stop"; exit 1; }
done
SPEC=$R/data/lora_spec; RING=$R/data/lora_ring
for s in 0 1; do [ -f $R/runs/exp113/m2_hetero_s$s.pt ] || { echo "== runs/exp113/m2_hetero_s$s.pt missing: stop"; exit 1; }; done
mkdir -p $O/lora $O/W $O/O $O/N $O/M $O/CL $O/CN $O/CM
ready() {
  while pgrep -f "pilot/small_run|pilot/wisig_cfr_run|pilot/wisig_one_run|pilot/wifirffi_run|pilot/wifirffi_bl|pilot/diag|pilot/shen_lora" > /dev/null; do sleep 60; done
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
# ---- LoRa: evaluation only
for s in 0 1; do
  t=m2_hetero_s$s
  [ -f $O/lora/$t.json ] && { echo "== skip lora $t"; continue; }
  ready; echo "== $(date) run lora $t"
  $PY pilot/shen_lora3.py --config hetero --seed $s --m2 --spec $SPEC --ring $RING --outdir $O/lora --eval_from $R/runs/exp113/$t.pt > $O/lora/$t.log 2>&1 \
    || { echo "== FAIL lora $t"; grep -E "Error|Traceback|failed" $O/lora/$t.log | cut -c1-160; }
done
echo "== $(date) EXP117_LORA_DONE"
# ---- WiFi_RFFI: retrain B2 + M7 with the copy-0 evaluation
blk_args() {
  case $1 in
    W) echo "--data $DW --data_md5 $MW --devs 4,5,6,7,8,10,11,12,13,14";;
    O) echo "--data $DO --data_md5 $MO --devs 1,2,3,6,7,8,9,12,13,14";;
    N) echo "--data $DN --data_md5 $MN --devs 1,2,3,6,7,8,9,12,13,14";;
    M) echo "--data $DM --data_md5 $MM --devs 1,2,3,6,7,8,9,12,13,14";;
    CL) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DO --extra_md5 $MO";;
    CN) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DN --extra_md5 $MN";;
    CM) echo "--data $DC --data_md5 $MC --devs 1,6,7,8,9,12,13,14 --extra_data $DM --extra_md5 $MM";;
  esac
}
for b in W O N M CL CN CM; do
  for s in 0 1 2 3 4; do for r in 1 2 3 4 5; do
    wd=$O/$b; t="${b}_P_tr${r}_pk9sr3-20_osup_s${s}"
    [ -f "$wd/$t.json" ] && { echo "== skip $t"; continue; }
    ready; echo "== $(date) run $t"
    $PY pilot/wifirffi_run13.py $(blk_args $b) --tag_prefix $b --workdir $wd --arm P --train_rx $r --seed $s --m7 > $wd/$t.log 2>&1 || echo "== FAIL $t"
    grep -E "Error|Traceback" $wd/$t.log | cut -c1-160
  done; done
  echo "== $(date) block $b done ($(ls $wd/*.json 2>/dev/null | wc -l) of 25 result files)"
done
( cd $R/runs && [ ! -e exp117.tar.gz ] && tar czf exp117.tar.gz exp117 && ls -l exp117.tar.gz && md5sum exp117.tar.gz )
echo "== $(date) EXP117_DONE"
