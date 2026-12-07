#!/bin/bash
# 2026-11-24 smoke test of qwen_lm_v14.py (20 training steps, 256-sample evaluation) for the three arms of
# run_week1124.sh, then --stage fresh on the cls smoke checkpoint (no accuracy check: the smoke json is a subset).
#   usage (in R/pilot): nohup bash smoke_week1124.sh > ../runs/week1124_smoke/smoke.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B; W=$R/runs/week1124_smoke
mkdir -p $W; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
for X in "--input freq --init random" "--input freq --head cls" "--input time"; do
  echo "== $(date) smoke $X"
  $PYQ pilot/qwen_lm_v14.py --code $IB --qwen $QW --seed 2023 $X --select acc --tag_extra smoke --workdir $W \
      --round 0 --max_steps 20 --eval_max 256 --base_n 256 || echo "== FAIL smoke $X"
done
echo "== $(date) smoke fresh cls"
$PYQ pilot/qwen_lm_v14.py --code $IB --qwen $QW --seed 2023 --input freq --head cls --stage fresh --workdir $W --round 0 \
    --init_from $W/weights/lm_freq_sft_cls_smoke_r0_s2023.pt --fresh_out $W/fresh_cls_smoke_r0.npz || echo "== FAIL smoke fresh"
ls -la $W $W/weights; echo "== $(date) SMOKE_DONE"
