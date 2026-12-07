#!/bin/bash
# 2026-11-20 (user: "试第 0、3 折"). qwen_lm_v7.py, Qwen3.5-0.8B, lm_head kept, freq input, full fine-tuning,
# seed 2023, no noise, SFT selected by validation accuracy (= the v5 "selacc" run, the current best 91.04 / 89.57)
# PLUS the missing-band augmentation (--hb_aug 0.5; the deficient training receivers and their band are detected
# from the training split only). Folds 0 and 3 only: the 7 deficient receivers are test receivers only in these
# two folds (fold 0: 3, 4, 6, 7; fold 3: 26, 29, 30). Paired comparison: v5 lm_freq_sft_selacc_r{0,3}_s2023.
# Waits until the GPU is free (shared server), checks disk space, smoke-tests v7 first (stops if the smoke fails).
#   usage (in R/pilot): nohup bash run_hb_chain.sh > ../logs/hb.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v7.py pilot/run_hb_chain.sh
df -h "$R" | tail -1; free -g | head -2
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 4000 ] && break
  echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
P="env/qwen/bin/python pilot/qwen_lm_v7.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq --select acc --hb_aug 0.5 --tag_extra selacc_hb"
# ---- smoke (256 samples per set, a few steps)
WS=$R/runs/qwen_lm_v7_smoke
echo "== $(date) smoke hb"
$P --workdir $WS --round 0 --eval_max 256 --base_n 256 --max_steps 6 --warmup 2 || { echo "SMOKE_FAIL hb"; exit 1; }
echo "== $(date) SMOKE_OK v7"
# ---- folds 0 and 3
W=$R/runs/qwen_lm_v7
for r in 0 3; do
  echo "== $(date) hb sft select acc r$r"; $P --workdir $W --round $r
done
echo "== $(date) HB_DONE"
