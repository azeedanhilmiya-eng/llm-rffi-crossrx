#!/bin/bash
# 2026-11-24 (user: "按清单来"; plan 03_experiments/本周补实验与报告计划_11-24.md; pre-registered as experiments 23-25 in
# 千问实验记录.md). Matched controls of model B (ManyRx, seed 2023, folds 0-3, the B command of qwen_lm_v8 / v5 with
# one switch changed each), then --stage fresh on every checkpoint (for the frame-structure reading):
#   A1 rand : --input freq --init random   (same architecture, no pretrained weights)         experiment 23
#   A3 time : --input time                  (time-domain IQ instead of the spectrum)           experiment 24
#   A2 cls  : --input freq --head cls       (new linear classification head, no LM head)       experiment 25
# Order A1 -> A3 -> A2. Every step skips when its output exists; nothing is overwritten.
#   usage (in R/pilot): nohup bash run_week1124.sh >> ../logs/week1124.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/qwen_lm_v14.py pilot/run_week1124.sh pilot/fresh_data2.py pilot/resync_eval.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
W=$R/runs/week1124; mkdir -p $W/fresh
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
s=2023
for arm in rand time cls; do
  case $arm in
    rand) X="--input freq --init random"; T=lm_freq_sft_rand_selacc ;;
    time) X="--input time";              T=lm_time_sft_selacc ;;
    cls)  X="--input freq --head cls";   T=lm_freq_sft_cls_selacc ;;
  esac
  for r in 0 1 2 3; do
    if [ -f $W/${T}_r${r}_s$s.json ]; then echo "== skip $arm r$r train (done)"; else
      ready; echo "== $(date) $arm r$r train"
      $PYQ pilot/qwen_lm_v14.py --code $IB --qwen $QW --seed $s $X --select acc --tag_extra selacc \
          --workdir $W --round $r || echo "== FAIL $arm r$r train"
    fi
    f=$W/fresh/fresh_${arm}_r$r.npz
    [ -f $f ] && { echo "== skip $arm r$r fresh (done)"; continue; }
    [ -f $W/weights/${T}_r${r}_s$s.pt ] || { echo "== no $arm r$r weights: skip fresh"; continue; }
    ready; echo "== $(date) $arm r$r fresh"
    $PYQ pilot/qwen_lm_v14.py --code $IB --qwen $QW --seed $s $X --stage fresh --workdir $W --round $r \
        --init_from $W/weights/${T}_r${r}_s$s.pt --expect_json $W/${T}_r${r}_s$s.json --expect_tol_pkts 3 \
        --fresh_out $f || echo "== FAIL $arm r$r fresh"
  done
  echo "== $(date) ARM_${arm}_DONE"
done
ls -la $W $W/fresh; echo "== $(date) WEEK1124_DONE"
