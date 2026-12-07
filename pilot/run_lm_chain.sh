#!/bin/bash
# 2026-11-16 overnight chain (user: "帮我跑一些数据，10h 之后我会看"; 师兄: keep lm_head, SFT then GRPO; first round
# without noise). qwen_lm.py, Qwen3.5-0.8B, fold 0, seed 2023, clean data only. Order = priority; a failed run does
# not stop the chain. Epoch caps for the long-prompt variants (ref, text) come from the smoke-test speed:
#   usage (in R): nohup bash pilot/run_lm_chain.sh EPOCHS_REF EPOCHS_TEXT > logs/qwen_lm.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
EREF=${1:-4}
ETXT=${2:-3}
W=$R/runs/qwen_lm
P="env/qwen/bin/python pilot/qwen_lm.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --workdir $W --round 0 --seed 2023"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== $(date) A time sft";  $P --input time
echo "== $(date) A time grpo"; [ -f $W/weights/lm_time_sft_r0_s2023.pt ] && $P --input time --stage grpo --init_from $W/weights/lm_time_sft_r0_s2023.pt
echo "== $(date) C freq sft";  $P --input freq
echo "== $(date) F ref sft (epoch cap $EREF)"; $P --input ref --epochs $EREF --micro 32 --eval_bs 32
echo "== $(date) E text sft (epoch cap $ETXT)"; $P --input text --epochs $ETXT --micro 16 --eval_bs 32
echo "== $(date) C freq grpo"; [ -f $W/weights/lm_freq_sft_r0_s2023.pt ] && $P --input freq --stage grpo --init_from $W/weights/lm_freq_sft_r0_s2023.pt
echo "== $(date) CHAIN_DONE"
