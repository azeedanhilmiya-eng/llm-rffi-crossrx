#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 75, pre-registered in 千问实验记录.md: the four external
# baselines on ManySig with seeds 2024 and 2025, exactly as run_manysig_bl.sh step 3 (seed 2023) with only the seed changed:
#   FAN stage 1 (patch 32; CR train+test, CRD test of the same weights); IB-RFF stage 2 (authors' per-fold alpha: CR 0.1 /
#   0.004 / 0.08 / 0.1, CRD 0.04 / 0.001 / 0.08 / 0.1); WaveMLP (J 4, K 16; CRD train+test, CR test of the same weights);
#   ASKNet (defaults; same). Output roots runs/manysig_s2024, runs/manysig_s2025 (new).
# Then bl_fsr.py (as run_fair_main.sh's blf) writes the per-window outputs runs/fair/manysig/<model>_s<seed>_r<fold>.npz;
# bl_fsr.py checks every export against the training log (<= 3.8 packets). Every step skips when its output exists.
# Nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig; HOOK=$B/hook
PYB=$R/env/rffi/bin/python; F=$R/runs/fair/manysig
echo "== $(date) exp75 start"
md5sum pilot/q1204_05_exp75.sh pilot/bl_fsr.py $HOOK/align_run.py $HOOK/cp_ckpt.py
[ "$(md5sum pilot/bl_fsr.py | cut -c1-8)" = f1bbe5df ] || { echo "== bl_fsr.py is not f1bbe5df: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run|main.py --dataset_name|align_run.py" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
for c in $IB $WM $AK; do
  [ -e "$c/dataset/ManySig/non_equalized/date1" ] || { echo "== $c cannot see ManySig: stop"; exit 1; }
done
[ -d $F ] || { echo "== $F missing: stop"; exit 1; }
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
acc_of() { grep -a "Test Accuracy" "$1" 2>/dev/null | tail -1 | awk '{printf "%.2f", $3 * 100}'; }
blf() {   # blf OUT MODEL CODE DATASET ROUND W_CR W_CRD LOG_CR LOG_CRD [extra]   (run_fair_main.sh's blf)
  local out=$1; shift
  [ -f "$out" ] && { echo "== skip $(basename $out) (done)"; return 0; }
  ready; echo "== $(date) bl_fsr $(basename $out)"
  $PYB pilot/bl_fsr.py --out "$out" --model "$1" --code "$2" --ib_code $IB --dataset "$3" --round "$4" \
      --w_cr "$5" --w_crd "$6" --log_cr "$7" --log_crd "$8" "${@:9}" || echo "== FAIL bl_fsr $(basename $out)"
}
ACR=(0.1 0.004 0.08 0.1); ACRD=(0.04 0.001 0.08 0.1)
for s in 2024 2025; do
  O=$R/runs/manysig_s$s; L=$O/logs; mkdir -p "$L"
  IBARGS="--patch_size 32 --seed $s --gpu 0 --epochs 200 --batch_size 128 --lr 0.001"
  for r in 0 1 2 3; do
    s1="FAN_DSCNN_32_128_2.0_0.0_0_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth"
    if [ ! -f $L/fan_r${r}_CR.log ]; then
      ready
      $PYB $HOOK/align_run.py --code $IB --workdir $O/fan --align none -- --dataset_name ManySig --exp CR --test_round $r \
          --pre_train 0 --alpha 0.0 --code_state train_test $IBARGS > $L/fan_r${r}_CR.log 2>&1 || echo "== FAIL fan s$s r$r CR"
      $PYB $HOOK/align_run.py --code $IB --workdir $O/fan --align none -- --dataset_name ManySig --exp CRD --test_round $r \
          --pre_train 0 --alpha 0.0 --code_state only_test $IBARGS > $L/fan_r${r}_CRD.log 2>&1 || echo "== FAIL fan s$s r$r CRD"
    fi
    echo "== $(date) FAN s$s r$r CR $(acc_of $L/fan_r${r}_CR.log) CRD $(acc_of $L/fan_r${r}_CRD.log)"
    if [ ! -f $L/ib_r${r}_CR.log ]; then
      $PYB $HOOK/cp_ckpt.py copy "$O/fan/weights/$s1" "$O/ibrff/weights/$s1" > $L/ib_r${r}_copy.log 2>&1 || echo "== FAIL ib s$s r$r copy"
      for e in CR CRD; do
        if [ $e = CR ]; then al=${ACR[$r]}; else al=${ACRD[$r]}; fi
        ready
        $PYB $HOOK/align_run.py --code $IB --workdir $O/ibrff --align none -- --dataset_name ManySig --exp $e --test_round $r \
            --pre_train 1 --alpha $al --code_state train_test $IBARGS > $L/ib_r${r}_$e.log 2>&1 || echo "== FAIL ib s$s r$r $e"
      done
    fi
    echo "== $(date) IB-RFF s$s r$r CR $(acc_of $L/ib_r${r}_CR.log) CRD $(acc_of $L/ib_r${r}_CRD.log)"
    for m in WM AK; do
      if [ $m = WM ]; then code=$WM; wd=$O/wavemlp; x="--wavelet_levels 4 --wavelet_kernel_size 16"; else code=$AK; wd=$O/asknet; x=""; fi
      mkdir -p $wd
      if [ ! -f $L/${m}_r${r}_CRD.log ]; then
        ready
        (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CRD --test_round $r $x --code_state train_test --seed $s \
            --gpu 0 > $L/${m}_r${r}_CRD.log 2>&1) || echo "== FAIL $m s$s r$r CRD"
        (cd $wd && $PYB $HOOK/cp_ckpt.py swap weights ManySig_CRD_ ManySig_CR_ round${r}_seed${s} > $L/${m}_r${r}_swap.log 2>&1) \
            || echo "== FAIL $m s$s r$r swap"
        (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CR --test_round $r $x --code_state only_test --seed $s \
            --gpu 0 > $L/${m}_r${r}_CR.log 2>&1) || echo "== FAIL $m s$s r$r CR"
      fi
      echo "== $(date) $m s$s r$r CR $(acc_of $L/${m}_r${r}_CR.log) CRD $(acc_of $L/${m}_r${r}_CRD.log)"
    done
    w="$O/fan/weights/$s1"
    blf $F/fan_s${s}_r$r.npz fan $IB ManySig $r "$w" "$w" $L/fan_r${r}_CR.log $L/fan_r${r}_CRD.log
    wi="$O/ibrff/weights/FAN_DSCNN_32_128_2.0_"
    blf $F/ibrff_s${s}_r$r.npz ibrff $IB ManySig $r "${wi}${ACR[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth" \
        "${wi}${ACRD[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth" $L/ib_r${r}_CR.log $L/ib_r${r}_CRD.log
    ww=$O/wavemlp/weights/ManySig; t="noeq_tx6_wave1_lvl4_learn1_randn_k16_wlrm1.0_date1_2_round${r}_seed${s}.pth"
    blf $F/wavemlp_s${s}_r$r.npz wavemlp $WM ManySig $r ${ww}_CR_$t ${ww}_CRD_$t $L/WM_r${r}_CR.log $L/WM_r${r}_CRD.log \
        --wm_levels 4 --wm_kernel 16
    wa=$O/asknet/weights/ManySig; t="date1_2_round${r}_seed${s}_ps64_d128_mlp2.0.pth"
    blf $F/asknet_s${s}_r$r.npz asknet $AK ManySig $r ${wa}_CR_$t ${wa}_CRD_$t $L/AK_r${r}_CR.log $L/AK_r${r}_CRD.log
  done
done
echo "== $(date) EXP75_DONE"
