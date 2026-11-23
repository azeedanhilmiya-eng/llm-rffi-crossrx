#!/bin/bash
# 2026-11-21 (师兄 via the user: "这个数据有两部分你再把另一部分再测一下" = the other WiSig subset, ManySig).
# Experiment 13, part 1: the authors' ManySig protocol (IB-RFF main.py: 6 tx, 12 rx, 4 folds of 3 test receivers,
# first 100 packets per cell, train days 1-2, CR / CRD, seed 2023) on lib613server's RTX 4090.
#  1. data: R/baselines/wisig_data/ManySig (official ManySig.pkl converted on the Mac with make_lab_format.py's layout,
#     non-equalized, first 200 of 1000 packets per cell); a dataset/ManySig link is added to a code directory only
#     if it does not resolve yet (new links only, nothing removed).
#  2. reproduction check: the authors' released FAN stage-1 ManySig weights, CR test, must give their logged
#     95.64 / 87.94 / 96.61 / 92.06 (within 0.05) -> validates the conversion (tx order, dtype). REPRO_OK or stop.
#  3. 4090 baselines, seed 2023, 4 folds: FAN stage 1 (patch 32; CR train+test, CRD test of the same weights),
#     IB-RFF stage 2 (authors' per-fold alpha: CR 0.1 / 0.004 / 0.08 / 0.1, CRD 0.04 / 0.001 / 0.08 / 0.1),
#     WaveMLP (J 4, K 16 as the authors' ManySig weights; CRD train+test, CR test of the same weights),
#     ASKNet (defaults; same).
#   usage (in R/pilot): nohup bash run_manysig_bl.sh >> ../logs/manysig_bl.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig; HOOK=$B/hook
DATA=$B/wisig_data/ManySig; O=$R/runs/manysig; L=$O/logs; mkdir -p "$L"
PYB=$R/env/rffi/bin/python
echo "== $(date) start"; md5sum pilot/run_manysig_bl.sh
n=$(ls $DATA/non_equalized/date{1,2,3,4}/rx_*_data.pkl 2>/dev/null | wc -l)
[ "$n" = 48 ] || { echo "== ManySig data: $n of 48 files: stop"; exit 1; }
for c in $IB $WM $AK; do
  [ -e "$c/dataset/ManySig/non_equalized/date1" ] || { ln -s "$DATA" "$c/dataset/ManySig" && echo "== linked $c/dataset/ManySig"; }
  [ -e "$c/dataset/ManySig/non_equalized/date1" ] || { echo "== $c cannot see ManySig: stop"; exit 1; }
done
acc_of() { grep -a "Test Accuracy" "$1" | tail -1 | awk '{printf "%.2f", $3 * 100}'; }
close() { awk -v a="$1" -v b="$2" 'BEGIN{d = a - b; exit !(d < 0.051 && d > -0.051)}'; }
IBARGS="--patch_size 32 --seed 2023 --gpu 0 --epochs 200 --batch_size 128 --lr 0.001"
# ---- 2. reproduction check with the authors' weights
EXP=(95.64 87.94 96.61 92.06)
for r in 0 1 2 3; do
  lg=$L/repro_fan_r$r.log
  $PYB $HOOK/align_run.py --code $IB --workdir $O/authors --align none -- --dataset_name ManySig --exp CR \
      --test_round $r --pre_train 0 --alpha 0.0 --code_state only_test $IBARGS > $lg 2>&1
  a=$(acc_of $lg); echo "== repro r$r: CR $a (authors' log ${EXP[$r]})"
  close "$a" "${EXP[$r]}" || { echo "== REPRO_FAIL r$r"; touch $O/REPRO_FAIL; exit 1; }
done
touch $O/REPRO_OK; echo "== $(date) REPRO_OK"
# ---- 3. baselines
ACR=(0.1 0.004 0.08 0.1); ACRD=(0.04 0.001 0.08 0.1)
for r in 0 1 2 3; do
  s1="FAN_DSCNN_32_128_2.0_0.0_0_ManySig_[1, 2]_test_round=${r}_seed=2023.pth"
  $PYB $HOOK/align_run.py --code $IB --workdir $O/fan --align none -- --dataset_name ManySig --exp CR --test_round $r \
      --pre_train 0 --alpha 0.0 --code_state train_test $IBARGS > $L/fan_r${r}_CR.log 2>&1 || echo "== FAIL fan r$r CR"
  $PYB $HOOK/align_run.py --code $IB --workdir $O/fan --align none -- --dataset_name ManySig --exp CRD --test_round $r \
      --pre_train 0 --alpha 0.0 --code_state only_test $IBARGS > $L/fan_r${r}_CRD.log 2>&1 || echo "== FAIL fan r$r CRD"
  echo "== $(date) FAN r$r CR $(acc_of $L/fan_r${r}_CR.log) CRD $(acc_of $L/fan_r${r}_CRD.log)"
  $PYB $HOOK/cp_ckpt.py copy "$O/fan/weights/$s1" "$O/ibrff/weights/$s1" > $L/ib_r${r}_copy.log 2>&1 || echo "== FAIL ib r$r copy"
  for e in CR CRD; do
    if [ $e = CR ]; then al=${ACR[$r]}; else al=${ACRD[$r]}; fi
    $PYB $HOOK/align_run.py --code $IB --workdir $O/ibrff --align none -- --dataset_name ManySig --exp $e --test_round $r \
        --pre_train 1 --alpha $al --code_state train_test $IBARGS > $L/ib_r${r}_$e.log 2>&1 || echo "== FAIL ib r$r $e"
  done
  echo "== $(date) IB-RFF r$r CR $(acc_of $L/ib_r${r}_CR.log) CRD $(acc_of $L/ib_r${r}_CRD.log)"
  for m in WM AK; do
    if [ $m = WM ]; then code=$WM; wd=$O/wavemlp; x="--wavelet_levels 4 --wavelet_kernel_size 16"; else code=$AK; wd=$O/asknet; x=""; fi
    mkdir -p $wd
    (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CRD --test_round $r $x --code_state train_test --seed 2023 \
        --gpu 0 > $L/${m}_r${r}_CRD.log 2>&1) || echo "== FAIL $m r$r CRD"
    (cd $wd && $PYB $HOOK/cp_ckpt.py swap weights ManySig_CRD_ ManySig_CR_ round${r}_seed2023 > $L/${m}_r${r}_swap.log 2>&1) \
        || echo "== FAIL $m r$r swap"
    (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CR --test_round $r $x --code_state only_test --seed 2023 \
        --gpu 0 > $L/${m}_r${r}_CR.log 2>&1) || echo "== FAIL $m r$r CR"
    echo "== $(date) $m r$r CR $(acc_of $L/${m}_r${r}_CR.log) CRD $(acc_of $L/${m}_r${r}_CRD.log)"
  done
done
echo "== $(date) MANYSIG_BL_DONE"
