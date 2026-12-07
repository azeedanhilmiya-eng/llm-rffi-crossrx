#!/bin/bash
# 2026-11-24 (user: "加上"): experiment 27 (pre-registered in 千问实验记录.md), queued AFTER run_week1124.sh.
#   A4 noprompt : --input freq --prompt none (qwen_lm_v15.py): the user turn holds only the signal tokens; everything
#                 else is model B's command (ManyRx, seed 2023, folds 0-3), then --stage fresh on every checkpoint.
# The GPU is busy with run_week1124.sh until then, so the smoke test (20 steps) runs here, first; a failed smoke
# stops the queue. Every step skips when its output exists; nothing is overwritten.
#   usage (in R/pilot): nohup bash run_week1124b.sh >> ../logs/week1124b.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start (waiting for run_week1124.sh)"; md5sum pilot/qwen_lm_v15.py pilot/run_week1124b.sh
while pgrep -f "bash run_week1124\.sh" > /dev/null; do sleep 300; done
echo "== $(date) run_week1124.sh has ended"
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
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
s=2023; X="--input freq --prompt none"; T=lm_freq_sft_noprompt_selacc
if [ ! -f $S/lm_freq_sft_noprompt_smoke_r0_s$s.json ]; then
  ready; echo "== $(date) smoke"
  $PYQ pilot/qwen_lm_v15.py --code $IB --qwen $QW --seed $s $X --select acc --tag_extra smoke --workdir $S \
      --round 0 --max_steps 20 --eval_max 256 --base_n 256 || { echo "== FAIL smoke: stop"; exit 1; }
fi
for r in 0 1 2 3; do
  if [ -f $W/${T}_r${r}_s$s.json ]; then echo "== skip noprompt r$r train (done)"; else
    ready; echo "== $(date) noprompt r$r train"
    $PYQ pilot/qwen_lm_v15.py --code $IB --qwen $QW --seed $s $X --select acc --tag_extra selacc \
        --workdir $W --round $r || echo "== FAIL noprompt r$r train"
  fi
  f=$W/fresh/fresh_noprompt_r$r.npz
  [ -f $f ] && { echo "== skip noprompt r$r fresh (done)"; continue; }
  [ -f $W/weights/${T}_r${r}_s$s.pt ] || { echo "== no noprompt r$r weights: skip fresh"; continue; }
  ready; echo "== $(date) noprompt r$r fresh"
  $PYQ pilot/qwen_lm_v15.py --code $IB --qwen $QW --seed $s $X --stage fresh --workdir $W --round $r \
      --init_from $W/weights/${T}_r${r}_s$s.pt --expect_json $W/${T}_r${r}_s$s.json --expect_tol_pkts 3 \
      --fresh_out $f || echo "== FAIL noprompt r$r fresh"
done
ls -la $W/fresh; echo "== $(date) WEEK1124B_DONE"
