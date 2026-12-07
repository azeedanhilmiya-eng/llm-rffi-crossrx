#!/bin/bash
# 2026-11-20: experiment 9 (missing-band augmentation), fold 1 instead of fold 3. Correction found during the smoke
# test: the 7 half-band B210 receivers are authors' indices 5, 8, 10, 11, 12, 14, 15, i.e. 6 of them are fold-1 test
# receivers, none is a fold-3 test receiver. Same settings as run_hb_chain.sh. Waits until the running fold-0 job
# (started by run_hb_chain.sh, whose parent bash is stopped beforehand so that it does not start fold 3) has finished,
# then until the GPU is free.
#   usage (in R/pilot): nohup bash run_hb_fold1.sh > ../logs/hb_fold1.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v7.py pilot/run_hb_fold1.sh
while pgrep -f "qwen_lm_v7.py" > /dev/null; do
  echo "== $(date) a qwen_lm_v7.py job is still running, waiting 5 min"; sleep 300
done
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 4000 ] && break
  echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
P="env/qwen/bin/python pilot/qwen_lm_v7.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq --select acc --hb_aug 0.5 --tag_extra selacc_hb"
echo "== $(date) hb sft select acc r1"; $P --workdir $R/runs/qwen_lm_v7 --round 1
echo "== $(date) HB_FOLD1_DONE"
