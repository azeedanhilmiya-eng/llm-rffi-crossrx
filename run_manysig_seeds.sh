#!/bin/bash
# 2026-11-23 (user: "先跑多种子"). Experiment 21 (pre-registered in 千问实验记录.md): is B's ManySig gap to the strong
# baselines stable over seeds? ManySig, authors' protocol, seeds 2024 and 2025 (seed 2023 = experiments 13 / 18).
#   Part 1 (now; small models, shares the GPU with run_exp20.sh, each step waits for >= 5 GB free GPU memory):
#     the four baselines with the commands of run_manysig_bl.sh (FAN patch 32; IB-RFF stage 2 from the same seed's
#     FAN, authors' per-fold alpha, CR and CRD in SEPARATE work directories so that folds 2 and 3 (same alpha for both)
#     keep both checkpoints; WaveMLP J 4, K 16; ASKNet defaults; CRD train+test, CR test of the same checkpoint), new
#     work directories under R/runs/manysig_seeds; then bl_fsr.py on every checkpoint.
#   Part 2 (after run_exp20.sh has ended): B = qwen_lm_v10.py --dataset ManySig, the command of run_manysig_qwen.sh
#     with --seed 2024 / 2025, folds 0-3; qwen_lm_v12.py --stage fresh on each; fair_report.py per seed (P = the
#     seed-2023 ManySig P: its +3 columns are reported, not judged); seeds_report.py over seeds 2023-2025.
# Every step skips when its output exists; nothing existing is overwritten.
#   usage (in R/pilot): nohup bash run_manysig_seeds.sh >> ../logs/manysig_seeds.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_manysig_seeds.sh pilot/bl_fsr.py pilot/qwen_lm_v10.py pilot/qwen_lm_v12.py \
    pilot/fair_report.py pilot/seeds_report.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYB=$R/env/rffi/bin/python; PYQ=$R/env/qwen/bin/python
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig; HOOK=$B/hook
QW=$R/models/Qwen3.5-0.8B
W=$R/runs/manysig_seeds; L=$W/logs; O=$R/runs/fair/manysig; RP=$R/runs/fair/reports; MS=$R/runs/qwen_lm_v10_manysig
mkdir -p $L $W/fan $W/ibrff_CR $W/ibrff_CRD $W/wavemlp $W/asknet $O
[ -e "$IB/dataset/ManySig/non_equalized/date1" ] && [ -e "$WM/dataset/ManySig/non_equalized/date1" ] \
    && [ -e "$AK/dataset/ManySig/non_equalized/date1" ] || { echo "== ManySig data links missing: stop"; exit 1; }
ready_small() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
acc_of() { grep -a "Test Accuracy" "$1" 2>/dev/null | tail -1 | awk '{printf "%.2f", $3 * 100}'; }
done_log() { grep -aq "Test Accuracy" "$1" 2>/dev/null; }
ACR=(0.1 0.004 0.08 0.1); ACRD=(0.04 0.001 0.08 0.1)
# ================================================================ part 1: baselines
for s in 2024 2025; do
  IBARGS="--patch_size 32 --seed $s --gpu 0 --epochs 200 --batch_size 128 --lr 0.001"
  for r in 0 1 2 3; do
    s1="FAN_DSCNN_32_128_2.0_0.0_0_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth"
    if done_log $L/fan_s${s}_r${r}_CRD.log; then echo "== skip FAN s$s r$r (done)"; else
      ready_small
      $PYB $HOOK/align_run.py --code $IB --workdir $W/fan --align none -- --dataset_name ManySig --exp CR --test_round $r \
          --pre_train 0 --alpha 0.0 --code_state train_test $IBARGS > $L/fan_s${s}_r${r}_CR.log 2>&1 || echo "== FAIL fan s$s r$r CR"
      $PYB $HOOK/align_run.py --code $IB --workdir $W/fan --align none -- --dataset_name ManySig --exp CRD --test_round $r \
          --pre_train 0 --alpha 0.0 --code_state only_test $IBARGS > $L/fan_s${s}_r${r}_CRD.log 2>&1 || echo "== FAIL fan s$s r$r CRD"
      echo "== $(date) FAN s$s r$r CR $(acc_of $L/fan_s${s}_r${r}_CR.log) CRD $(acc_of $L/fan_s${s}_r${r}_CRD.log)"
    fi
    for e in CR CRD; do
      if [ $e = CR ]; then al=${ACR[$r]}; else al=${ACRD[$r]}; fi
      lg=$L/ib_s${s}_r${r}_$e.log
      if done_log $lg; then echo "== skip IB s$s r$r $e (done)"; continue; fi
      $PYB $HOOK/cp_ckpt.py copy "$W/fan/weights/$s1" "$W/ibrff_$e/weights/$s1" > $L/ib_s${s}_r${r}_${e}_copy.log 2>&1 \
          || { echo "== FAIL IB copy s$s r$r $e"; continue; }
      ready_small
      $PYB $HOOK/align_run.py --code $IB --workdir $W/ibrff_$e --align none -- --dataset_name ManySig --exp $e --test_round $r \
          --pre_train 1 --alpha $al --code_state train_test $IBARGS > $lg 2>&1 || echo "== FAIL IB s$s r$r $e"
      echo "== $(date) IB-RFF s$s r$r $e (alpha $al) $(acc_of $lg)"
    done
    for m in WM AK; do
      if [ $m = WM ]; then code=$WM; wd=$W/wavemlp; x="--wavelet_levels 4 --wavelet_kernel_size 16"; else code=$AK; wd=$W/asknet; x=""; fi
      if done_log $L/${m}_s${s}_r${r}_CR.log; then echo "== skip $m s$s r$r (done)"; continue; fi
      ready_small
      (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CRD --test_round $r $x --code_state train_test --seed $s \
          --gpu 0 > $L/${m}_s${s}_r${r}_CRD.log 2>&1) || echo "== FAIL $m s$s r$r CRD"
      (cd $wd && $PYB $HOOK/cp_ckpt.py swap weights ManySig_CRD_ ManySig_CR_ round${r}_seed$s > $L/${m}_s${s}_r${r}_swap.log 2>&1) \
          || echo "== FAIL $m s$s r$r swap"
      (cd $wd && $PYB $code/main.py --dataset_name ManySig --exp CR --test_round $r $x --code_state only_test --seed $s \
          --gpu 0 > $L/${m}_s${s}_r${r}_CR.log 2>&1) || echo "== FAIL $m s$s r$r CR"
      echo "== $(date) $m s$s r$r CR $(acc_of $L/${m}_s${s}_r${r}_CR.log) CRD $(acc_of $L/${m}_s${s}_r${r}_CRD.log)"
    done
    # per-packet outputs (bl_fsr.py checks every checkpoint against its own log first)
    blf() {   # blf OUT MODEL CODE W_CR W_CRD LOG_CR LOG_CRD [extra]
      local out=$1; shift
      [ -f "$out" ] && { echo "== skip $(basename $out) (done)"; return 0; }
      ready_small
      $PYB pilot/bl_fsr.py --out "$out" --model "$1" --code "$2" --ib_code $IB --dataset ManySig --round $r \
          --w_cr "$3" --w_crd "$4" --log_cr "$5" --log_crd "$6" "${@:7}" > $L/blfsr_$(basename $out .npz).log 2>&1 \
          || { echo "== FAIL bl_fsr $(basename $out)"; tail -3 $L/blfsr_$(basename $out .npz).log; }
    }
    w="$W/fan/weights/$s1"
    blf $O/fan_s${s}_r$r.npz fan $IB "$w" "$w" $L/fan_s${s}_r${r}_CR.log $L/fan_s${s}_r${r}_CRD.log
    blf $O/ibrff_s${s}_r$r.npz ibrff $IB \
        "$W/ibrff_CR/weights/FAN_DSCNN_32_128_2.0_${ACR[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth" \
        "$W/ibrff_CRD/weights/FAN_DSCNN_32_128_2.0_${ACRD[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=${s}.pth" \
        $L/ib_s${s}_r${r}_CR.log $L/ib_s${s}_r${r}_CRD.log
    t="noeq_tx6_wave1_lvl4_learn1_randn_k16_wlrm1.0_date1_2_round${r}_seed$s.pth"
    blf $O/wavemlp_s${s}_r$r.npz wavemlp $WM $W/wavemlp/weights/ManySig_CR_$t $W/wavemlp/weights/ManySig_CRD_$t \
        $L/WM_s${s}_r${r}_CR.log $L/WM_s${s}_r${r}_CRD.log --wm_levels 4 --wm_kernel 16
    t="date1_2_round${r}_seed${s}_ps64_d128_mlp2.0.pth"
    blf $O/asknet_s${s}_r$r.npz asknet $AK $W/asknet/weights/ManySig_CR_$t $W/asknet/weights/ManySig_CRD_$t \
        $L/AK_s${s}_r${r}_CR.log $L/AK_s${s}_r${r}_CRD.log
  done
done
echo "== $(date) PART1_BASELINES_DONE"
# ================================================================ part 2: B (after run_exp20.sh)
while pgrep -f "run_exp20.sh" > /dev/null; do echo "== $(date) waiting for run_exp20.sh"; sleep 300; done
for s in 2024 2025; do
  COMMON="--code $IB --qwen $QW --seed $s --dataset ManySig --input freq --select acc --tag_extra selacc"
  for r in 0 1 2 3; do
    if [ -f $MS/lm_freq_sft_selacc_r${r}_s$s.json ]; then echo "== skip B ManySig s$s r$r (done)"; else
      ready; echo "== $(date) B ManySig s$s r$r"
      $PYQ pilot/qwen_lm_v10.py $COMMON --workdir $MS --round $r || echo "== FAIL B ManySig s$s r$r"
    fi
    f=$O/fresh_B_s${s}_r$r.npz
    [ -f $f ] && { echo "== skip B ManySig fresh s$s r$r (done)"; continue; }
    [ -f $MS/weights/lm_freq_sft_selacc_r${r}_s$s.pt ] || { echo "== no B ManySig s$s r$r weights: skip"; continue; }
    ready; echo "== $(date) B ManySig fresh s$s r$r"
    $PYQ pilot/qwen_lm_v12.py --code $IB --qwen $QW --seed $s --dataset ManySig --input freq --stage fresh \
        --workdir $O --round $r --init_from $MS/weights/lm_freq_sft_selacc_r${r}_s$s.pt \
        --expect_json $MS/lm_freq_sft_selacc_r${r}_s$s.json --expect_tol_pkts 3 --fresh_out $f \
        || echo "== FAIL B ManySig fresh s$s r$r"
  done
  have=1
  for r in 0 1 2 3; do for m in fresh_B_s$s fan_s$s ibrff_s$s wavemlp_s$s asknet_s$s; do
    [ -f $O/${m}_r$r.npz ] || have=0; done; done
  if [ $have = 1 ] && [ ! -f $RP/manysig_s$s.json ]; then
    $PYB pilot/fair_report.py --b "$O/fresh_B_s${s}_r{r}.npz" --p "$O/fresh_p_r{r}.npz" \
        --bl fan="$O/fan_s${s}_r{r}.npz" --bl ibrff="$O/ibrff_s${s}_r{r}.npz" --bl wavemlp="$O/wavemlp_s${s}_r{r}.npz" \
        --bl asknet="$O/asknet_s${s}_r{r}.npz" --label "exp 21 ManySig seed $s (P = ManySig P seed 2023: +3 columns not judged)" \
        --out $RP/manysig_s$s.json > $RP/manysig_s$s.txt 2>&1 && head -3 $RP/manysig_s$s.txt || echo "== FAIL report ManySig s$s"
  else
    echo "== report ManySig s$s: inputs missing or report exists, skipped"
  fi
done
[ -f $RP/seeds_manysig.txt ] || { $PYB pilot/seeds_report.py $RP manysig_s2023 manysig_s2024 manysig_s2025 > $RP/seeds_manysig.txt 2>&1; cat $RP/seeds_manysig.txt; }
echo "== $(date) MANYSIG_SEEDS_DONE"
