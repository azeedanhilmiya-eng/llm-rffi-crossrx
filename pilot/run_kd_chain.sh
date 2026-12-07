#!/bin/bash
# 2026-11-20 (user: "试集成蒸馏"). Experiment 10: ensemble distillation into one Qwen3.5-0.8B frequency-input SFT model
# (lm_head kept, seed 2023, selected by validation accuracy = the v5 "selacc" setting), folds 0 and 1.
# Teachers (all trained on the same training packets, seed 2023): B = v5 freq SFT, T = v6 time+freq SFT,
# P = method-1 Qwen classifier (time IQ), F = FAN (authors' code, NE_none). Their test-set ensemble: CR 92.29 / CRD 91.24.
# KD: tau 4, alpha 0.5 (fixed in advance). Paired comparison: v5 lm_freq_sft_selacc_r{0,1}_s2023.
# Waits until the GPU is free, checks disk space, smoke-tests the student on fold 0 (stops if it fails).
#   usage (in R/pilot): nohup bash run_kd_chain.sh > ../logs/kd.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v8.py pilot/dump_ext.py pilot/run_kd_chain.sh
df -h "$R" | tail -1; free -g | head -2
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 4000 ] && break
  echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
PY=env/qwen/bin/python
V5=$R/runs/qwen_lm_v5/weights; V6=$R/runs/qwen_lm_v6/weights; QP=$R/runs/qwen_pilot/weights
FANW=$R/baselines/runs_align_ne/none/weights
W=$R/runs/qwen_lm_v8; KD=$W/teachers; mkdir -p "$KD"
COMMON="--code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023"
P8="$PY pilot/qwen_lm_v8.py $COMMON"
for r in 0 1; do
  echo "== $(date) teachers r$r"
  $P8 --input freq --stage dump --workdir $W --round $r --init_from $V5/lm_freq_sft_selacc_r${r}_s2023.pt \
      --dump_out $KD/teach_B_r$r.npz
  $P8 --input tf --stage dump --workdir $W --round $r --init_from $V6/lm_tf_sft_selacc_r${r}_s2023.pt \
      --dump_out $KD/teach_T_r$r.npz
  $PY pilot/dump_ext.py --code $R/baselines/train/IB-RFF --round $r --seed 2023 \
      --p $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt --qwen $R/models/Qwen3.5-0.8B --p_out $KD/teach_P_r$r.npz \
      --fan $FANW --fan_out $KD/teach_F_r$r.npz
  T4="$KD/teach_B_r$r.npz,$KD/teach_T_r$r.npz,$KD/teach_P_r$r.npz,$KD/teach_F_r$r.npz"
  for f in ${T4//,/ }; do [ -f "$f" ] || { echo "== TEACHER_MISSING $f"; continue 2; }; done
  if [ "$r" = 0 ]; then
    echo "== $(date) smoke kd"
    $P8 --input freq --select acc --kd "$T4" --tag_extra selacc_kd --workdir $R/runs/qwen_lm_v8_smoke --round 0 \
        --eval_max 256 --base_n 256 --max_steps 6 --warmup 2 || { echo "SMOKE_FAIL kd"; exit 1; }
    echo "== $(date) SMOKE_OK v8"
  fi
  echo "== $(date) kd sft select acc r$r"
  $P8 --input freq --select acc --kd "$T4" --tag_extra selacc_kd --workdir $W --round $r
done
echo "== $(date) KD_DONE"
