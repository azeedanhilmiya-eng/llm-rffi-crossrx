#!/bin/bash
# 2026-11-22 (user: "我去连桌面，你把完整结果算出来"). Experiment 16 (pre-registered in 千问实验记录.md): frame-structure
# reading with the plain frequency LLM B (v5 selacc, no distillation). Inference only: qwen_lm_v11.py --stage fresh on
# B's checkpoints, folds 0-3 -> B's probabilities on seen_same / seen_d34 / CR / CRD / CRf / CRDf and on the
# re-synchronised copy of every shifted window. P's outputs on the same sets exist already (experiment 12).
#   usage (in R/pilot): nohup bash run_fsr_B.sh >> ../logs/fsr_B.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v11.py pilot/fresh_data2.py pilot/run_fsr_B.sh
PY=env/qwen/bin/python; V5=$R/runs/qwen_lm_v5; O=$R/runs/qwen_lm_v11_fsrB; mkdir -p $O
for r in 0 1 2 3; do
  [ -f $O/fresh_B_r$r.npz ] && { echo "== skip r$r (done)"; continue; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
  echo "== $(date) B fresh r$r"
  $PY pilot/qwen_lm_v11.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq \
      --stage fresh --workdir $O --round $r --init_from $V5/weights/lm_freq_sft_selacc_r${r}_s2023.pt \
      --expect_json $V5/lm_freq_sft_selacc_r${r}_s2023.json --fresh_out $O/fresh_B_r$r.npz || echo "== FAIL r$r"
done
ls -la $O; echo "== $(date) FSR_B_DONE"
