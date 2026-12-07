#!/bin/bash
# 2026-11-29 (user: "论文可以边写边跑。你现在开始补manysig的吧，多种子接着"). Experiment 38 (pre-registered in
# 千问实验记录.md): P-aug (qwen_run_v5.py = v3 + v2's --dataset; the recipe of experiment 33's pretrained arm,
# --init pretrained --shift_aug 0.5, everything else default), each checkpoint followed by fresh_ext2.py.
# Order:
#   1. ManySig 20-step smoke;
#   2. ManySig seeds 2023, 2024, 2025, folds 0-3;
#   3. ManyRx seeds 2024, 2025, folds 0-3 (seed 2023 = experiment 33).
# Analysis (numpy) is done afterwards, not here. Every step skips when its output exists; nothing is overwritten.
#   usage (in R/pilot): nohup bash run_exp38.sh >> ../logs/exp38.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_exp38.sh pilot/qwen_run_v5.py pilot/fresh_ext2.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp38; mkdir -p $E/fresh $E/smoke
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---------------------------------------------------------------- 1. smoke (ManySig)
if [ ! -f $E/smoke/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.json ]; then
  ready; echo "== $(date) ManySig P-aug smoke"
  $PYQ pilot/qwen_run_v5.py --dataset ManySig --code $IB --qwen $QW --workdir $E/smoke --init pretrained --round 0 \
      --seed 2023 --shift_aug 0.5 --max_steps 20 --no_probes || echo "== FAIL smoke"
fi
[ -f $E/smoke/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.json ] || { echo "== SMOKE_FAIL: stop"; exit 1; }
echo "== $(date) SMOKE_OK"
# ---------------------------------------------------------------- 2-3. training + per-packet outputs
run_block() {   # run_block DATASET SEED
  local ds=$1 s=$2 W=$R/runs/exp38/$1
  mkdir -p $W
  for r in 0 1 2 3; do
    tag=qwen_Qwen3.5-0.8B_pretrained_saug_r${r}_s$s
    if [ -f $W/$tag.json ]; then echo "== skip $ds s$s r$r train (done)"; else
      ready; echo "== $(date) $ds P-aug s$s r$r train"
      $PYQ pilot/qwen_run_v5.py --dataset $ds --code $IB --qwen $QW --workdir $W --init pretrained --round $r \
          --seed $s --shift_aug 0.5 || echo "== FAIL $ds s$s r$r train"
    fi
    f=$E/fresh/fresh_paug_${ds}_s${s}_r$r.npz
    [ -f $f ] && { echo "== skip $ds s$s r$r fresh (done)"; continue; }
    [ -f $W/weights/$tag.pt ] || { echo "== no $ds s$s r$r weights: skip fresh"; continue; }
    ready; echo "== $(date) $ds P-aug s$s r$r fresh"
    $PYQ pilot/fresh_ext2.py --dataset $ds --tol_pkts 3 --code $IB --round $r --seed $s --qwen $QW \
        --p $W/weights/$tag.pt --expect_json $W/$tag.json --out $f || echo "== FAIL $ds s$s r$r fresh"
  done
  echo "== $(date) BLOCK_${ds}_s${s}_DONE"
}
for s in 2023 2024 2025; do run_block ManySig $s; done
for s in 2024 2025; do run_block ManyRx $s; done
echo "== $(date) EXP38_DONE"
