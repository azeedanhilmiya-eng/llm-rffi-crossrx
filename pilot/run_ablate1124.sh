#!/bin/bash
# 2026-11-24 (user: "做消融"): experiment 31 (pre-registered in 千问实验记录.md): period-head ablation of the pretrained
# time-domain P, folds 0-3, seed 2023. Inference only; shares the GPU with run_order1124.sh.
#   usage (in R/pilot): nohup bash run_ablate1124.sh >> ../logs/ablate1124.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_ablate1124.sh pilot/mech_ablate.py pilot/mech_common.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B; QP=$R/runs/qwen_pilot; M=$R/runs/mech1124
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
for r in 0 1 2 3; do
  [ -f $M/ablate_r$r.json ] && { echo "== skip r$r (done)"; continue; }
  ready_small; echo "== $(date) ablate r$r"
  $PYQ pilot/mech_ablate.py --code $IB --qwen $QW --round $r --p $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt \
      --out $M/ablate_r$r.json || echo "== FAIL ablate r$r"
done
ls -la $M/ablate_r*.json; echo "== $(date) ABLATE1124_DONE"
