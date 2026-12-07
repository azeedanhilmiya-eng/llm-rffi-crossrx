#!/bin/bash
# 2026-11-24: experiment 30, B part again. The first run (run_mech1124.sh) ran out of GPU memory in the attention pass
# (B-aug training holds ~17 GB; eval_bs 128 with output_attentions / hidden states of the ~70-token prompt).
# Same commands with --eval_bs 32; then mech_probe.py again into probe_all.json (probe.json of the first run is kept).
#   usage (in R/pilot): nohup bash run_mech1124b.sh >> ../logs/mech1124b.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_mech1124b.sh pilot/qwen_lm_v17.py pilot/mech_common.py pilot/mech_probe.py
PYQ=$R/env/qwen/bin/python; PYB=$R/env/rffi/bin/python
IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B; V5=$R/runs/qwen_lm_v5; W=$R/runs/week1124; M=$R/runs/mech1124
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
for r in 0 1 2 3; do
  if [ ! -f $M/bpre_r$r.npz ]; then
    ready_small; echo "== $(date) B pre r$r"
    $PYQ pilot/qwen_lm_v17.py --code $IB --qwen $QW --seed 2023 --input freq --stage mech --workdir $M --round $r --eval_bs 32 \
        --init_from $V5/weights/lm_freq_sft_selacc_r${r}_s2023.pt --expect_json $V5/lm_freq_sft_selacc_r${r}_s2023.json \
        --mech_out $M/bpre_r$r.npz || echo "== FAIL B pre r$r"
  fi
  if [ ! -f $M/brand_r$r.npz ]; then
    ready_small; echo "== $(date) B rand r$r"
    $PYQ pilot/qwen_lm_v17.py --code $IB --qwen $QW --seed 2023 --input freq --init random --stage mech --workdir $M --round $r \
        --eval_bs 32 --init_from $W/weights/lm_freq_sft_rand_selacc_r${r}_s2023.pt \
        --expect_json $W/lm_freq_sft_rand_selacc_r${r}_s2023.json --mech_out $M/brand_r$r.npz || echo "== FAIL B rand r$r"
  fi
done
$PYB pilot/mech_probe.py --dir $M --out $M/probe_all.json || echo "== FAIL probe"
ls -la $M; echo "== $(date) MECH1124B_DONE"
