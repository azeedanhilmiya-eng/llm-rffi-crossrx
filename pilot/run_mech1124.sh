#!/bin/bash
# 2026-11-24 (user: "登记并做"): experiment 30, mechanism analyses (pre-registered in 千问实验记录.md), inference only.
# Per fold (ManyRx, seed 2023): mech_p.py (P pretrained vs random), qwen_lm_v17.py --stage mech (B pretrained, B
# random), mech_bl.py (FAN, IB-RFF, WaveMLP, ASKNet CR checkpoints of experiment 17); then mech_probe.py.
# Shares the GPU with run_order1124.sh (each step waits for >= 5 GB free memory). Nothing is overwritten.
#   usage (in R/pilot): nohup bash run_mech1124.sh >> ../logs/mech1124.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_mech1124.sh pilot/mech_common.py pilot/mech_p.py pilot/qwen_lm_v17.py pilot/mech_bl.py pilot/mech_probe.py
PYQ=$R/env/qwen/bin/python; PYB=$R/env/rffi/bin/python
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig
QW=$R/models/Qwen3.5-0.8B; QP=$R/runs/qwen_pilot; V5=$R/runs/qwen_lm_v5; W=$R/runs/week1124; M=$R/runs/mech1124
mkdir -p $M
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
ACR=(0.08 0.008 0.004 0.01)
for r in 0 1 2 3; do
  if [ ! -f $M/p_r$r.npz ]; then
    ready_small; echo "== $(date) P r$r"
    $PYQ pilot/mech_p.py --code $IB --qwen $QW --round $r --p_pre $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt \
        --p_rand $QP/weights/qwen_Qwen3.5-0.8B_random_r${r}_s2023.pt --out $M/p_r$r.npz || echo "== FAIL P r$r"
  fi
  if [ ! -f $M/bpre_r$r.npz ]; then
    ready_small; echo "== $(date) B pre r$r"
    $PYQ pilot/qwen_lm_v17.py --code $IB --qwen $QW --seed 2023 --input freq --stage mech --workdir $M --round $r \
        --init_from $V5/weights/lm_freq_sft_selacc_r${r}_s2023.pt --expect_json $V5/lm_freq_sft_selacc_r${r}_s2023.json \
        --mech_out $M/bpre_r$r.npz || echo "== FAIL B pre r$r"
  fi
  if [ ! -f $M/brand_r$r.npz ]; then
    ready_small; echo "== $(date) B rand r$r"
    $PYQ pilot/qwen_lm_v17.py --code $IB --qwen $QW --seed 2023 --input freq --init random --stage mech --workdir $M --round $r \
        --init_from $W/weights/lm_freq_sft_rand_selacc_r${r}_s2023.pt --expect_json $W/lm_freq_sft_rand_selacc_r${r}_s2023.json \
        --mech_out $M/brand_r$r.npz || echo "== FAIL B rand r$r"
  fi
  for m in fan ibrff wavemlp asknet; do
    [ -f $M/${m}_r$r.npz ] && continue
    case $m in
      fan)     code=$IB; w="$B/runs_align_ne/none/weights/FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round=${r}_seed=2023.pth"; x="" ;;
      ibrff)   code=$IB; w="$B/runs_ibrff/none/weights/FAN_DSCNN_16_128_2.0_${ACR[$r]}_1_ManyRx_[1, 2]_test_round=${r}_seed=2023.pth"; x="" ;;
      wavemlp) code=$WM; w="$B/runs_wavemlp/weights/ManyRx_CR_noeq_tx10_wave1_lvl5_learn1_randn_k32_wlrm1.0_date1_2_round${r}_seed2023.pth"; x="--wm_levels 5 --wm_kernel 32" ;;
      asknet)  code=$AK; w="$B/runs_asknet/weights/ManyRx_CR_date1_2_round${r}_seed2023_ps64_d128_mlp2.0.pth"; x="" ;;
    esac
    ready_small; echo "== $(date) $m r$r"
    $PYB pilot/mech_bl.py --model $m --code $code --ib_code $IB --round $r --w "$w" --out $M/${m}_r$r.npz $x || echo "== FAIL $m r$r"
  done
done
$PYB pilot/mech_probe.py --dir $M --out $M/probe.json || echo "== FAIL probe"
ls -la $M; echo "== $(date) MECH1124_DONE"
