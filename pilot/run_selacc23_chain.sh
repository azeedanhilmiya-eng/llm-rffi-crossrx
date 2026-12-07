#!/bin/bash
# 2026-11-18 (user: "补跑第 2、3 折"). Same as run_selacc_chain.sh (md5 2aa02946) for folds 2 and 3, without the
# smoke test (qwen_lm_v5.py md5 fcbb9eec already ran folds 0-1 end to end): Qwen3.5-0.8B, lm_head kept, freq input,
# full fine-tuning, seed 2023, no noise; SFT selected by validation ACCURACY (the same run also evaluates its
# loss-best epoch) -> GRPO from that SFT with v2's GRPO rule. Waits until the GPU is free; checks disk space.
#   usage (in R/pilot): nohup bash run_selacc23_chain.sh > ../logs/selacc23.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v5.py pilot/run_selacc23_chain.sh
df -h "$R" | tail -1
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 4000 ] && break
  echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
W=$R/runs/qwen_lm_v5
B="env/qwen/bin/python pilot/qwen_lm_v5.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq --tag_extra selacc --workdir $W"
for r in 2 3; do
  CK=$W/weights/lm_freq_sft_selacc_r${r}_s2023.pt
  echo "== $(date) sft select acc r$r"; $B --round $r --select acc
  echo "== $(date) grpo r$r"; [ -f "$CK" ] && $B --round $r --stage grpo --init_from "$CK"
done
echo "== $(date) SELACC23_DONE"
