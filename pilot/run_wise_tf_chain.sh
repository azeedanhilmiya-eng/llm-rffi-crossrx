#!/bin/bash
# 2026-11-19 (user: "顺序1和2都跑吧，你给排上"). qwen_lm_v6.py, Qwen3.5-0.8B, full fine-tuning, seed 2023, no noise.
#  1. weight-space ensembles, NO training (--stage eval), folds 0-3, on the finished checkpoints:
#     WiSE-FT interpolation of the v5 SFT (selected by validation accuracy) with the pretrained Qwen,
#     a = 0.5 / 0.7 / 0.8 / 0.9 / 0.95 / 1.0 (1.0 = the checkpoint itself), plus two uniform soups:
#     soup0 = v2 SFT (loss-selected) + v5 SFT;  soup1 = v2 SFT + v2 GRPO + v5 SFT.          (~20 min per fold)
#  2. time + frequency in one prompt (--input tf), SFT selected by validation accuracy, folds 0-3, no GRPO
#     (GRPO added +0.05 on average after the v5 SFT fix).                                     (~2.5 h per fold)
# Waits until the GPU is free (shared server), checks disk space, smoke-tests both stages first.
#   usage (in R/pilot): nohup bash run_wise_tf_chain.sh > ../logs/wise_tf.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v6.py pilot/run_wise_tf_chain.sh
df -h "$R" | tail -1; free -g | head -2
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 4000 ] && break
  echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
V2=$R/runs/qwen_lm/weights; V5=$R/runs/qwen_lm_v5/weights
P="env/qwen/bin/python pilot/qwen_lm_v6.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --tag_extra selacc"
# ---- smoke (256 samples per set, a few steps)
WS=$R/runs/qwen_lm_v6_smoke
echo "== $(date) smoke eval"
$P --input freq --stage eval --workdir $WS --round 0 --eval_max 256 --wise 0.9,1.0 \
   --init_from $V5/lm_freq_sft_selacc_r0_s2023.pt --soup $V2/lm_freq_sft_r0_s2023.pt,$V5/lm_freq_sft_selacc_r0_s2023.pt \
   || { echo "SMOKE_FAIL eval"; exit 1; }
echo "== $(date) smoke tf"
$P --input tf --select acc --workdir $WS --round 0 --eval_max 256 --base_n 256 --max_steps 6 --warmup 2 \
   || { echo "SMOKE_FAIL tf"; exit 1; }
echo "== $(date) SMOKE_OK v6"
# ---- 1. weight-space ensembles, folds 0-3
W=$R/runs/qwen_lm_v6
for r in 0 1 2 3; do
  FT=$V5/lm_freq_sft_selacc_r${r}_s2023.pt
  echo "== $(date) eval wise + soups r$r"
  $P --input freq --stage eval --workdir $W --round $r --init_from $FT \
     --soup $V2/lm_freq_sft_r${r}_s2023.pt,$FT --soup $V2/lm_freq_sft_r${r}_s2023.pt,$V2/lm_freq_grpo_r${r}_s2023.pt,$FT
done
echo "== $(date) EVAL_DONE"
# ---- 2. time + frequency input, folds 0-3
for r in 0 1 2 3; do
  echo "== $(date) tf sft select acc r$r"; $P --input tf --select acc --workdir $W --round $r
done
echo "== $(date) WISE_TF_DONE"
