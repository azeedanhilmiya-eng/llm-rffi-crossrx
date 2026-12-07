#!/bin/bash
# 2026-11-24 (user: "加，排到前面"): new order of the week's GPU queue, experiment 29 (B-aug) moved forward:
#   1. wait for the running qwen_lm_v14.py step (A1, started by the stopped run_week1124.sh), then the rest of A1
#      (the same commands as run_week1124.sh, arm rand; every step skips when its output exists);
#   2. B-aug: qwen_lm_v16.py --input freq --shift_aug 0.5 (20-step smoke first; a failed smoke skips B-aug), folds 0-3,
#      then --stage fresh;
#   3. bash run_week1124.sh (skips A1, runs A3 time and A2 cls); 4. bash run_week1124b.sh (A4 noprompt).
#   usage (in R/pilot): nohup bash run_order1124.sh >> ../logs/order1124.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/qwen_lm_v16.py pilot/qwen_lm_v14.py pilot/run_order1124.sh pilot/run_week1124.sh pilot/run_week1124b.sh
while pgrep -f "pilot/qwen_lm_v14\.py" > /dev/null; do sleep 120; done
echo "== $(date) running A1 step has ended"
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
W=$R/runs/week1124; S=$R/runs/week1124_smoke; mkdir -p $W/fresh $S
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
arm() {   # arm NAME SCRIPT TAG FLAGS...
  local name=$1 py=$2 T=$3; shift 3
  for r in 0 1 2 3; do
    if [ -f $W/${T}_r${r}_s$s.json ]; then echo "== skip $name r$r train (done)"; else
      ready; echo "== $(date) $name r$r train"
      $PYQ pilot/$py --code $IB --qwen $QW --seed $s "$@" --select acc --tag_extra selacc --workdir $W --round $r \
          || echo "== FAIL $name r$r train"
    fi
    f=$W/fresh/fresh_${name}_r$r.npz
    [ -f $f ] && { echo "== skip $name r$r fresh (done)"; continue; }
    [ -f $W/weights/${T}_r${r}_s$s.pt ] || { echo "== no $name r$r weights: skip fresh"; continue; }
    local FX=(); for x in "$@"; do case $x in --shift_aug) skipnext=1; continue;; esac; if [ -n "$skipnext" ]; then skipnext=; continue; fi; FX+=("$x"); done
    ready; echo "== $(date) $name r$r fresh"
    $PYQ pilot/$py --code $IB --qwen $QW --seed $s "${FX[@]}" --stage fresh --workdir $W --round $r \
        --init_from $W/weights/${T}_r${r}_s$s.pt --expect_json $W/${T}_r${r}_s$s.json --expect_tol_pkts 3 \
        --fresh_out $f || echo "== FAIL $name r$r fresh"
  done
  echo "== $(date) ARM_${name}_DONE"
}
arm rand qwen_lm_v14.py lm_freq_sft_rand_selacc --input freq --init random
if [ ! -f $S/lm_freq_sft_saug_smoke_r0_s$s.json ]; then
  ready; echo "== $(date) B-aug smoke"
  $PYQ pilot/qwen_lm_v16.py --code $IB --qwen $QW --seed $s --input freq --shift_aug 0.5 --select acc --tag_extra smoke \
      --workdir $S --round 0 --max_steps 20 --eval_max 256 --base_n 256 || echo "== FAIL B-aug smoke"
fi
if [ -f $S/lm_freq_sft_saug_smoke_r0_s$s.json ]; then
  arm saug qwen_lm_v16.py lm_freq_sft_saug_selacc --input freq --shift_aug 0.5
else
  echo "== B-aug smoke failed: B-aug skipped"
fi
echo "== $(date) handing over to run_week1124.sh"; bash pilot/run_week1124.sh >> $R/logs/week1124.log 2>&1
echo "== $(date) handing over to run_week1124b.sh"; bash pilot/run_week1124b.sh >> $R/logs/week1124b.log 2>&1
echo "== $(date) ORDER1124_DONE"
