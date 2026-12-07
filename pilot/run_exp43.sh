#!/bin/bash
# 2026-12-01 (user: "做吧，我打开了"). Experiment 43 (B2), pre-registered in 千问实验记录.md: which part of the
# decoder carries the pretrained structure of the time-domain reader P (component transplant, fold-0 pilot). Order:
#   1. init check (CPU): qwen_run_v8.py --init_check (groups complete; keep none = permutation of the pretrained
#      tensors; every group keeps exactly its pretrained tensors, the rest equal keep none) - stop if it fails;
#   2. smoke: --keep_pretrained mlp, 20 steps, no probes - stop if it fails;
#   3. ManyRx, seed 2023, fold 0, shift augmentation 0.5, no probes: keep mlp, deltanet, full_attn, first_half,
#      second_half (the rest shuffled exactly as E5), each followed by fresh_ext2.py.
# Every step skips when its output exists; nothing is overwritten.   usage (in R/pilot):
#   nohup bash run_exp43.sh >> ../logs/exp43.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_exp43.sh pilot/qwen_run_v8.py pilot/fresh_ext2.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -2
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp43
mkdir -p $E/smoke $E/fresh
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---------------------------------------------------------------- 1. init check (CPU)
if [ ! -f $E/init_check.json ]; then
  echo "== $(date) init check (CPU)"
  CUDA_VISIBLE_DEVICES= $PYQ pilot/qwen_run_v8.py --code $IB --qwen $QW --workdir $E/smoke --init shuffled --round 0 \
      --seed 2023 --init_check $E/init_check.json || { echo "== FAIL init check: stop"; exit 1; }
fi
[ -f $E/init_check.json ] || { echo "== init_check.json missing: stop"; exit 1; }
# ---------------------------------------------------------------- 2. smoke
tag=qwen_Qwen3.5-0.8B_shuffled_keep-mlp_saug_r0_s2023
if [ ! -f $E/smoke/$tag.json ]; then
  ready; echo "== $(date) smoke keep mlp"
  $PYQ pilot/qwen_run_v8.py --code $IB --qwen $QW --workdir $E/smoke --init shuffled --keep_pretrained mlp --round 0 \
      --seed 2023 --shift_aug 0.5 --max_steps 20 --no_probes || { echo "== FAIL smoke: stop"; exit 1; }
fi
[ -f $E/smoke/$tag.json ] || { echo "== smoke json missing: stop"; exit 1; }
echo "== $(date) smoke ok"
# ---------------------------------------------------------------- 3. five variants, fold 0
for k in mlp deltanet full_attn first_half second_half; do
  tag=qwen_Qwen3.5-0.8B_shuffled_keep-${k}_saug_r0_s2023
  if [ -f $E/$tag.json ]; then echo "== skip $k train (done)"; else
    ready; echo "== $(date) train keep $k"
    $PYQ pilot/qwen_run_v8.py --code $IB --qwen $QW --workdir $E --init shuffled --keep_pretrained $k --round 0 \
        --seed 2023 --shift_aug 0.5 --no_probes || echo "== FAIL train $k"
  fi
  f=$E/fresh/fresh_keep-${k}_r0.npz
  [ -f $f ] && { echo "== skip $k fresh (done)"; continue; }
  [ -f $E/weights/$tag.pt ] || { echo "== no weights for $k: skip fresh"; continue; }
  ready; echo "== $(date) fresh $k"
  $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round 0 --seed 2023 --qwen $QW --p $E/weights/$tag.pt \
      --expect_json $E/$tag.json --out $f || echo "== FAIL fresh $k"
done
echo "== $(date) EXP43_DONE"
