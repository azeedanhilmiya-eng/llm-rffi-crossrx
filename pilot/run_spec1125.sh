#!/bin/bash
# 2026-11-25 (user "登记并跑"): experiment 34 (pre-registered in 千问实验记录.md), inference only.
# qwen_lm_v18.py --stage spec on B (qwen_lm_v5 selacc) and B-aug (week1124 saug selacc), seed 2023, folds 0-3.
# Runs next to experiment 33 (P-aug training holds ~9.3 GB): starts each step when >= 5000 MiB of GPU memory are free.
# Smoke first: fold 0, B, 256 packets per set (the full-CR json check included). Nothing is overwritten.
#   usage (in R/pilot): nohup bash run_spec1125.sh >> ../logs/spec1125.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_spec1125.sh pilot/qwen_lm_v18.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
V5=$R/runs/qwen_lm_v5; W=$R/runs/week1124; S=$R/runs/spec1125; mkdir -p $S/smoke
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk: stop"; exit 1; }
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
ck_of() {   # model fold -> checkpoint json
  if [ "$1" = B ]; then echo "$V5/weights/lm_freq_sft_selacc_r$2_s2023.pt $V5/lm_freq_sft_selacc_r$2_s2023.json"
  else echo "$W/weights/lm_freq_sft_saug_selacc_r$2_s2023.pt $W/lm_freq_sft_saug_selacc_r$2_s2023.json"; fi
}
if [ ! -f $S/smoke/spec_B_r0.npz ]; then
  ready_small; echo "== $(date) smoke"; set -- $(ck_of B 0)
  $PYQ pilot/qwen_lm_v18.py --code $IB --qwen $QW --seed 2023 --input freq --stage spec --workdir $S/smoke --round 0 \
      --eval_bs 32 --spec_n 256 --tag_extra B --init_from $1 --expect_json $2 --spec_out $S/smoke/spec_B_r0.npz \
      || { echo "== FAIL smoke: stop"; exit 1; }
fi
for r in 0 1 2 3; do
  for m in B Baug; do
    f=$S/spec_${m}_r$r.npz
    [ -f $f ] && { echo "== skip $m r$r (done)"; continue; }
    set -- $(ck_of $m $r)
    [ -f $1 ] || { echo "== no checkpoint $1: skip"; continue; }
    ready_small; echo "== $(date) $m r$r"
    $PYQ pilot/qwen_lm_v18.py --code $IB --qwen $QW --seed 2023 --input freq --stage spec --workdir $S --round $r \
        --eval_bs 32 --tag_extra $m --init_from $1 --expect_json $2 --spec_out $f || echo "== FAIL $m r$r"
  done
done
ls -la $S; echo "== $(date) SPEC1125_DONE"
