#!/bin/bash
# 2026-11-22, experiment 19 (seeds), baseline side; runs next to run_fair_main.sh (small models: a few GB of GPU
# memory; each step waits until at least 5 GB are free). ManyRx, the authors' code and arguments of the seed-2023 runs
# (make_chains_bl.py), seeds 2024 and 2025, 4 folds:
#   IB-RFF stage 2 from the 4090's own stage-1 FAN checkpoint of the same seed (runs_align_ne, copied, not retrained),
#     author alpha per fold; CR and CRD in SEPARATE work directories (fold 1 has the same alpha for both, and one work
#     directory would let the CRD run overwrite the CR checkpoint, as happened for seed 2023);
#   WaveMLP (--wavelet_levels 5 --wavelet_kernel_size 32) and ASKNet (defaults): CRD train+test, the same checkpoint
#     tested on CR (cp_ckpt.py swap), as for seed 2023;
# then bl_fsr.py on every new checkpoint (outputs for fair_report.py). FAN's seeds 2024 / 2025 exist already.
# New work directories only (runs_*_seeds); every step skips when its output exists.
#   usage (in R/pilot): nohup bash run_fair_blseeds.sh >> ../logs/fair_blseeds.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"; md5sum pilot/bl_fsr.py pilot/run_fair_blseeds.sh baselines/hook/align_run.py baselines/hook/cp_ckpt.py
PYB=$R/env/rffi/bin/python
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig; HOOK=$B/hook
O=$R/runs/fair; L=$O/bl_seeds_logs; mkdir -p $L $O/manyrx
WIB=$B/runs_ibrff_seeds; WWM=$B/runs_wavemlp_seeds; WAK=$B/runs_asknet_seeds; mkdir -p $WIB/CR $WIB/CRD $WWM $WAK
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
acc_of() { grep -a "Test Accuracy" "$1" 2>/dev/null | tail -1 | awk '{printf "%.2f", $3 * 100}'; }
ACR=(0.08 0.008 0.004 0.01); ACRD=(0.01 0.008 0.08 0.004)
for s in 2024 2025; do
  for r in 0 1 2 3; do
    # ---- IB-RFF stage 2
    s1="FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round=${r}_seed=${s}.pth"
    for e in CR CRD; do
      if [ $e = CR ]; then al=${ACR[$r]}; else al=${ACRD[$r]}; fi
      lg=$L/IB_s${s}_r${r}_${e}_a$al.log
      if grep -aq "Test Accuracy" $lg 2>/dev/null; then echo "== skip IB s$s r$r $e (done)"; continue; fi
      $PYB $HOOK/cp_ckpt.py copy "$B/runs_align_ne/none/weights/$s1" "$WIB/$e/weights/$s1" > $L/IB_s${s}_r${r}_${e}_copy.log 2>&1 \
          || { echo "== FAIL IB copy s$s r$r $e"; continue; }
      ready; echo "== $(date) IB-RFF s$s r$r $e (alpha $al)"
      $PYB $HOOK/align_run.py --code $IB --workdir $WIB/$e --align none -- --dataset_name ManyRx --exp $e \
          --patch_size 16 --test_round $r --pre_train 1 --alpha $al --code_state train_test --epochs 200 \
          --batch_size 128 --lr 0.001 --seed $s --gpu 0 > $lg 2>&1 || echo "== FAIL IB s$s r$r $e"
      echo "== $(date) IB-RFF s$s r$r $e $(acc_of $lg)"
    done
    # ---- WaveMLP, ASKNet
    for m in WM AK; do
      if [ $m = WM ]; then code=$WM; wd=$WWM; x="--wavelet_levels 5 --wavelet_kernel_size 32"; else code=$AK; wd=$WAK; x=""; fi
      if grep -aq "Test Accuracy" $L/${m}_s${s}_r${r}_CR.log 2>/dev/null; then echo "== skip $m s$s r$r (done)"; continue; fi
      ready; echo "== $(date) $m s$s r$r"
      (cd $wd && $PYB $code/main.py --dataset_name ManyRx --exp CRD --test_round $r $x --code_state train_test --seed $s \
          --gpu 0 > $L/${m}_s${s}_r${r}_CRD.log 2>&1) || echo "== FAIL $m s$s r$r CRD"
      (cd $wd && $PYB $HOOK/cp_ckpt.py swap weights ManyRx_CRD_ ManyRx_CR_ round${r}_seed$s > $L/${m}_s${s}_r${r}_swap.log 2>&1) \
          || echo "== FAIL $m s$s r$r swap"
      (cd $wd && $PYB $code/main.py --dataset_name ManyRx --exp CR --test_round $r $x --code_state only_test --seed $s \
          --gpu 0 > $L/${m}_s${s}_r${r}_CR.log 2>&1) || echo "== FAIL $m s$s r$r CR"
      echo "== $(date) $m s$s r$r CR $(acc_of $L/${m}_s${s}_r${r}_CR.log) CRD $(acc_of $L/${m}_s${s}_r${r}_CRD.log)"
    done
    # ---- per-packet outputs for the fair report
    out=$O/manyrx/ibrff_s${s}_r$r.npz
    if [ ! -f $out ]; then
      ready
      $PYB pilot/bl_fsr.py --out $out --model ibrff --code $IB --ib_code $IB --dataset ManyRx --round $r \
          --w_cr "$WIB/CR/weights/FAN_DSCNN_16_128_2.0_${ACR[$r]}_1_ManyRx_[1, 2]_test_round=${r}_seed=${s}.pth" \
          --w_crd "$WIB/CRD/weights/FAN_DSCNN_16_128_2.0_${ACRD[$r]}_1_ManyRx_[1, 2]_test_round=${r}_seed=${s}.pth" \
          --log_cr $L/IB_s${s}_r${r}_CR_a${ACR[$r]}.log --log_crd $L/IB_s${s}_r${r}_CRD_a${ACRD[$r]}.log \
          || echo "== FAIL bl_fsr ibrff s$s r$r"
    fi
    t="noeq_tx10_wave1_lvl5_learn1_randn_k32_wlrm1.0_date1_2_round${r}_seed$s.pth"
    out=$O/manyrx/wavemlp_s${s}_r$r.npz
    if [ ! -f $out ]; then
      ready
      $PYB pilot/bl_fsr.py --out $out --model wavemlp --code $WM --ib_code $IB --dataset ManyRx --round $r \
          --w_cr $WWM/weights/ManyRx_CR_$t --w_crd $WWM/weights/ManyRx_CRD_$t --log_cr $L/WM_s${s}_r${r}_CR.log \
          --log_crd $L/WM_s${s}_r${r}_CRD.log --wm_levels 5 --wm_kernel 32 || echo "== FAIL bl_fsr wavemlp s$s r$r"
    fi
    t="date1_2_round${r}_seed${s}_ps64_d128_mlp2.0.pth"
    out=$O/manyrx/asknet_s${s}_r$r.npz
    if [ ! -f $out ]; then
      ready
      $PYB pilot/bl_fsr.py --out $out --model asknet --code $AK --ib_code $IB --dataset ManyRx --round $r \
          --w_cr $WAK/weights/ManyRx_CR_$t --w_crd $WAK/weights/ManyRx_CRD_$t --log_cr $L/AK_s${s}_r${r}_CR.log \
          --log_crd $L/AK_s${s}_r${r}_CRD.log || echo "== FAIL bl_fsr asknet s$s r$r"
    fi
  done
  echo "== $(date) BL_SEED_${s}_DONE"
done
echo "== $(date) FAIR_BLSEEDS_DONE"
