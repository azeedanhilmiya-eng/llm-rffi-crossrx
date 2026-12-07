#!/bin/bash
# 2026-11-21. Experiment 13, part 2: our main LLM ("B": Qwen3.5-0.8B, LM head kept, frequency input, full fine-tuning,
# selection by validation accuracy, seed 2023, no noise, no KD) on the authors' ManySig protocol, 4 folds, with
# qwen_lm_v10.py --dataset ManySig. Waits for run_manysig_bl.sh's reproduction check (REPRO_OK; stops on REPRO_FAIL),
# smoke-tests fold 0, then trains folds 0-3 one after the other. The baselines may share the GPU (small models).
#   usage (in R/pilot): nohup bash run_manysig_qwen.sh >> ../logs/manysig_qwen.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
O=$R/runs/manysig
echo "== $(date) start"; md5sum pilot/qwen_lm_v10.py pilot/run_manysig_qwen.sh
while [ ! -e $O/REPRO_OK ]; do
  [ -e $O/REPRO_FAIL ] && { echo "== REPRO_FAIL: stop"; exit 1; }
  sleep 30
done
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
PY=env/qwen/bin/python
COMMON="--code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --dataset ManySig --input freq --select acc --tag_extra selacc"
ready; echo "== $(date) smoke"
$PY pilot/qwen_lm_v10.py $COMMON --workdir $R/runs/qwen_lm_v10_manysig_smoke --round 0 --eval_max 256 --base_n 256 \
    --max_steps 6 --warmup 2 || { echo "== SMOKE_FAIL"; exit 1; }
echo "== $(date) SMOKE_OK"
for r in 0 1 2 3; do
  ready; echo "== $(date) B ManySig r$r"
  $PY pilot/qwen_lm_v10.py $COMMON --workdir $R/runs/qwen_lm_v10_manysig --round $r || echo "== FAIL B r$r"
done
echo "== $(date) MANYSIG_QWEN_DONE"
