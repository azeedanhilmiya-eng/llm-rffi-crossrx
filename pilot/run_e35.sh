#!/bin/bash
# 2026-11-26 (user "登记并跑"): experiment 35 (pre-registered in 千问实验记录.md; derivation in 机理分析_11-26.md).
#   E9  e9_cfo.py (CPU): per-packet CFO etc. for all 128 ManyRx units;
#   E1-E4 qwen_lm_v19.py --stage spec --spec_set e35: B, B random-init, B-aug, folds 0-3 (seen_same + CR, 4000 each);
#   E6-E8 p_mech35.py: P, P random-init, P-aug, P-aug random-init, folds 0-3;
#   E5  qwen_run_v4.py --init shuffled --shift_aug 0.5, folds 0-3 + fresh_ext2.py, AFTER run_order1125.sh has ended.
# Inference steps share the GPU with the running queue (start when >= 5000 MiB are free). Smoke tests first; a failed
# smoke stops its part. Nothing is overwritten (every step skips when its output exists).
#   usage (in R/pilot): nohup bash run_e35.sh >> ../logs/e35.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_e35.sh pilot/qwen_lm_v19.py pilot/p_mech35.py pilot/qwen_run_v4.py pilot/e9_cfo.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
V5=$R/runs/qwen_lm_v5; W=$R/runs/week1124; QP=$R/runs/qwen_pilot; QPA=$R/runs/paug1125; E=$R/runs/e35
mkdir -p $E/smoke $E/fresh
avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 10 ] || { echo "== only ${avail} GB free on the project disk: stop"; exit 1; }
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
ready_train() {
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
bck() {   # B variant, fold -> "checkpoint json init"
  case $1 in
    B)     echo "$V5/weights/lm_freq_sft_selacc_r$2_s2023.pt $V5/lm_freq_sft_selacc_r$2_s2023.json pretrained";;
    Brand) echo "$W/weights/lm_freq_sft_rand_selacc_r$2_s2023.pt $W/lm_freq_sft_rand_selacc_r$2_s2023.json random";;
    Baug)  echo "$W/weights/lm_freq_sft_saug_selacc_r$2_s2023.pt $W/lm_freq_sft_saug_selacc_r$2_s2023.json pretrained";;
  esac
}
pm() {   # fold -> the four --m arguments of p_mech35.py
  echo "--m P-pre=$QP/weights/qwen_Qwen3.5-0.8B_pretrained_r$1_s2023.pt=$QP/qwen_Qwen3.5-0.8B_pretrained_r$1_s2023.json" \
       "--m P-rand=$QP/weights/qwen_Qwen3.5-0.8B_random_r$1_s2023.pt=$QP/qwen_Qwen3.5-0.8B_random_r$1_s2023.json" \
       "--m Paug-pre=$QPA/weights/qwen_Qwen3.5-0.8B_pretrained_saug_r$1_s2023.pt=$QPA/qwen_Qwen3.5-0.8B_pretrained_saug_r$1_s2023.json" \
       "--m Paug-rand=$QPA/weights/qwen_Qwen3.5-0.8B_random_saug_r$1_s2023.pt=$QPA/qwen_Qwen3.5-0.8B_random_saug_r$1_s2023.json"
}
# ---------------------------------------------------------------- E9 (CPU)
if [ ! -f $E/e9_cfo.npz ]; then
  echo "== $(date) E9"; $PYQ pilot/e9_cfo.py --code $IB --out $E/e9_cfo.npz || echo "== FAIL E9"
fi
# ---------------------------------------------------------------- smoke tests (inference)
SMOKE_OK=1
if [ ! -f $E/smoke/spec35_B_r0.npz ]; then
  ready_small; echo "== $(date) smoke v19"; set -- $(bck B 0)
  $PYQ pilot/qwen_lm_v19.py --code $IB --qwen $QW --seed 2023 --input freq --stage spec --spec_set e35 --spec_n 64 \
      --workdir $E/smoke --round 0 --eval_bs 32 --tag_extra Be35 --init $3 --init_from $1 --expect_json $2 \
      --spec_out $E/smoke/spec35_B_r0.npz || { echo "== FAIL smoke v19"; SMOKE_OK=0; }
fi
if [ ! -f $E/smoke/pm35_r0.npz ]; then
  ready_small; echo "== $(date) smoke p_mech35"
  $PYQ pilot/p_mech35.py --code $IB --qwen $QW --round 0 --n_cr 128 --n_seen 128 --draws 1 --eps 0.01 --no_check \
      --m P-pre=$QP/weights/qwen_Qwen3.5-0.8B_pretrained_r0_s2023.pt=$QP/qwen_Qwen3.5-0.8B_pretrained_r0_s2023.json \
      --out $E/smoke/pm35_r0.npz || { echo "== FAIL smoke p_mech35"; SMOKE_OK=0; }
fi
[ "$SMOKE_OK" = 1 ] || { echo "== smoke failed: inference part stopped"; }
# ---------------------------------------------------------------- E1-E4 and E6-E8
if [ "$SMOKE_OK" = 1 ]; then
  for r in 0 1 2 3; do
    for m in B Brand Baug; do
      f=$E/spec35_${m}_r$r.npz
      [ -f $f ] && { echo "== skip $m r$r (done)"; continue; }
      set -- $(bck $m $r)
      [ -f $1 ] || { echo "== no checkpoint $1: skip"; continue; }
      ready_small; echo "== $(date) E1-E4 $m r$r"
      $PYQ pilot/qwen_lm_v19.py --code $IB --qwen $QW --seed 2023 --input freq --stage spec --spec_set e35 --spec_n 4000 \
          --workdir $E --round $r --eval_bs 32 --tag_extra ${m}e35 --init $3 --init_from $1 --expect_json $2 \
          --spec_out $f || echo "== FAIL E1-E4 $m r$r"
    done
    f=$E/pm35_r$r.npz
    if [ -f $f ]; then echo "== skip p_mech35 r$r (done)"; else
      ready_small; echo "== $(date) E6-E8 r$r"
      $PYQ pilot/p_mech35.py --code $IB --qwen $QW --round $r $(pm $r) --out $f || echo "== FAIL E6-E8 r$r"
    fi
  done
fi
echo "== $(date) E35_INFERENCE_DONE"
# ---------------------------------------------------------------- E5 (training) after the main queue
while pgrep -f "run_order1125\.sh" > /dev/null; do sleep 300; done
echo "== $(date) run_order1125.sh has ended: E5"
if [ ! -f $E/smoke/qwen_Qwen3.5-0.8B_shuffled_saug_r0_s2023.json ]; then
  ready_train; echo "== $(date) E5 smoke"
  $PYQ pilot/qwen_run_v4.py --code $IB --qwen $QW --workdir $E/smoke --init shuffled --round 0 --seed 2023 --shift_aug 0.5 \
      --max_steps 20 --no_probes || echo "== FAIL E5 smoke"
fi
if [ -f $E/smoke/qwen_Qwen3.5-0.8B_shuffled_saug_r0_s2023.json ]; then
  for r in 0 1 2 3; do
    tag=qwen_Qwen3.5-0.8B_shuffled_saug_r${r}_s2023
    if [ -f $E/$tag.json ]; then echo "== skip E5 r$r train (done)"; else
      ready_train; echo "== $(date) E5 r$r train"
      $PYQ pilot/qwen_run_v4.py --code $IB --qwen $QW --workdir $E --init shuffled --round $r --seed 2023 --shift_aug 0.5 \
          || echo "== FAIL E5 r$r train"
    fi
    f=$E/fresh/fresh_shuf_r$r.npz
    [ -f $f ] && { echo "== skip E5 r$r fresh (done)"; continue; }
    [ -f $E/weights/$tag.pt ] || { echo "== no E5 r$r weights: skip fresh"; continue; }
    ready_train; echo "== $(date) E5 r$r fresh"
    $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round $r --seed 2023 --qwen $QW --p $E/weights/$tag.pt \
        --expect_json $E/$tag.json --out $f || echo "== FAIL E5 r$r fresh"
  done
else
  echo "== E5 smoke failed: E5 skipped"
fi
ls -la $E $E/fresh; echo "== $(date) E35_DONE"
