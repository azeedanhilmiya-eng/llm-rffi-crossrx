#!/bin/bash
# 2026-11-21 (user: "可以用"). Experiment 12 pre-check (方案设计_11-21, red-team fixes a + b): evaluation only, NO
# training. Per fold:
#   qwen_lm_v9.py --stage fresh : the KD student of experiment 10 on seen_same / seen_d34 / CR / CRD, on the FRESH
#                                 packets 101-200 of the same test receivers (CRf / CRDf; evaluation only), and on the
#                                 re-synchronised copies of shifted windows (resync_eval.py's rule);
#   fresh_ext.py                : P (method-1 time classifier, teacher of experiment 10) on the same six sets.
# Both first check that they reproduce their own earlier numbers (stop otherwise).
# Pre-registered decision (千问实验记录.md, 实验 12): the routed dual-read training runs only if the zero-cost KD x P
# product routing (packets with snr0 < 10 dB) gains >= +0.3 on BOTH CRf and CRDf (4-fold means).
# Re-running after a failure skips the steps whose output already exists (the python scripts never overwrite).
#   usage (in R/pilot): nohup bash run_fresh_chain.sh >> ../logs/fresh.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v9.py pilot/fresh_ext.py pilot/fresh_data.py pilot/resync_eval.py pilot/run_fresh_chain.sh
df -h "$R" | tail -1
PY=env/qwen/bin/python
V8=$R/runs/qwen_lm_v8; QP=$R/runs/qwen_pilot
W=$R/runs/qwen_lm_v9; O=$W/fresh
for f in $V8/weights/lm_freq_sft_selacc_kd_r{0,1,2,3}_s2023.pt $V8/lm_freq_sft_selacc_kd_r{0,1,2,3}_s2023.json \
         $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r{0,1,2,3}_s2023.pt $QP/qwen_Qwen3.5-0.8B_pretrained_r{0,1,2,3}_s2023.json \
         $V8/teachers/teach_P_r{0,1,2,3}.npz pilot/qwen_lm_v9.py pilot/fresh_ext.py pilot/fresh_data.py \
         pilot/resync_eval.py pilot/diag_fan_errors.py $PY; do
  [ -e "$f" ] || { echo "== MISSING $f: stop"; exit 1; }
done
echo "== all inputs present"
mkdir -p "$O"
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 4000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
for r in 0 1 2 3; do
  if [ -f "$O/fresh_kd_r$r.npz" ]; then echo "== skip KD r$r (done)"; else
    ready; echo "== $(date) KD fresh r$r"
    $PY pilot/qwen_lm_v9.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023 --input freq \
        --stage fresh --workdir $W --round $r --init_from $V8/weights/lm_freq_sft_selacc_kd_r${r}_s2023.pt \
        --expect_json $V8/lm_freq_sft_selacc_kd_r${r}_s2023.json --fresh_out $O/fresh_kd_r$r.npz \
        || { echo "== FRESH_KD_FAIL r$r"; exit 1; }
  fi
  if [ -f "$O/fresh_p_r$r.npz" ]; then echo "== skip P r$r (done)"; else
    ready; echo "== $(date) P fresh r$r"
    $PY pilot/fresh_ext.py --code $R/baselines/train/IB-RFF --round $r --seed 2023 \
        --p $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt --qwen $R/models/Qwen3.5-0.8B \
        --teach_p $V8/teachers/teach_P_r$r.npz --expect_json $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.json \
        --out $O/fresh_p_r$r.npz || { echo "== FRESH_P_FAIL r$r"; exit 1; }
  fi
done
ls -la "$O"
echo "== $(date) FRESH_DONE"
