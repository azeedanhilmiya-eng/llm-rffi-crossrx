#!/bin/bash
# 2026-11-16 smoke test of qwen_lm.py: every input variant end to end (5 steps, 256 eval samples), then GRPO from the
# time-SFT smoke weights. Measures s/step and memory. Workdir runs/qwen_lm_smoke (thrown-away weights).
# usage (in R): nohup bash pilot/smoke_lm.sh > logs/qwen_lm_smoke.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
W=$R/runs/qwen_lm_smoke
P="env/qwen/bin/python pilot/qwen_lm.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --workdir $W --round 0 --seed 2023 --max_steps 5 --eval_max 256 --base_n 128"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== $(date) time sft";  $P --input time
echo "== $(date) time grpo"; $P --input time --stage grpo --init_from $W/weights/lm_time_sft_r0_s2023.pt
echo "== $(date) freq sft";  $P --input freq
echo "== $(date) ref sft";   $P --input ref --micro 32 --eval_bs 32
echo "== $(date) text sft";  $P --input text --micro 16 --eval_bs 32
echo "== $(date) SMOKE_DONE"
