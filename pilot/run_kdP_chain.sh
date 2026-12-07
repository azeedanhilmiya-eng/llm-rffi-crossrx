#!/bin/bash
# 2026-11-21 (user: "这个确实要跑"). Experiment 14: distillation from P ONLY (cross-view: the pretrained time-domain
# LLM classifier of method 1 -> the frequency LLM student). Everything else is experiment 10's KD: tau 4, alpha 0.5,
# seed 2023, selection by validation accuracy, same student recipe, same teacher file teach_P_r<r>.npz (checked by
# labels + IQ checksum). qwen_lm_v10.py (ManyRx default = v8's training path). Folds 3, 1, 2, 0 (most flagged windows
# first). Starts only after the ManySig Qwen chain has finished.
#   usage (in R/pilot): nohup bash run_kdP_chain.sh >> ../logs/kdP.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v10.py pilot/run_kdP_chain.sh
while pgrep -f run_manysig_qwen.sh > /dev/null; do echo "== $(date) waiting for the ManySig Qwen chain"; sleep 300; done
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
PY=env/qwen/bin/python; KD=$R/runs/qwen_lm_v8/teachers; W=$R/runs/qwen_lm_v10_kdP
for r in 0 1 2 3; do [ -f $KD/teach_P_r$r.npz ] || { echo "== MISSING teach_P_r$r.npz: stop"; exit 1; }; done
COMMON="--code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq --select acc --tag_extra selacc_kdP"
ready; echo "== $(date) smoke"
$PY pilot/qwen_lm_v10.py $COMMON --kd $KD/teach_P_r0.npz --workdir $R/runs/qwen_lm_v10_kdP_smoke --round 0 \
    --eval_max 256 --base_n 256 --max_steps 6 --warmup 2 || { echo "== SMOKE_FAIL"; exit 1; }
echo "== $(date) SMOKE_OK"
for r in 3 1 2 0; do
  ready; echo "== $(date) kdP r$r"
  $PY pilot/qwen_lm_v10.py $COMMON --kd $KD/teach_P_r$r.npz --workdir $W --round $r || echo "== FAIL kdP r$r"
done
echo "== $(date) KDP_DONE"
