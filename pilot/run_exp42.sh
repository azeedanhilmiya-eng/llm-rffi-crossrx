#!/bin/bash
# 2026-12-01 (user: "不要丢掉我们的帧检测模块。你按照你自己的想法先做吧"). Experiment 42, pre-registered in 千问实验记录.md:
# how the time-domain reader P is fine-tuned (deep dive into the language model, step 1). Order:
#   1. B1  wdelta_p.py (CPU): where full fine-tuning changes P-aug's decoder (pretrained / shuffled / random init);
#   2. A1 smoke: qwen_run_v7.py --freeze norms and --lpft, 20 steps each (fold 0, no probes);
#   3. A0  wise_p.py: weight interpolation of P-aug, ManyRx seeds 2023-2025 x folds 0-3 (pretrained init), then the
#          shuffled-init control (E5 checkpoints, seed 2023, folds 0-3);
#   4. A1 pilot (fold 0, seed 2023): FRZ (lr 1e-3) and LP-FT, each followed by fresh_ext2.py.
# The frame-state analysis (complete reading with B) is done locally afterwards. Every step skips when its output
# exists; nothing is overwritten.   usage (in R/pilot): nohup bash run_exp42.sh >> ../logs/exp42.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_exp42.sh pilot/qwen_run_v7.py pilot/wise_p.py pilot/wdelta_p.py pilot/fresh_ext2.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
QPA=$R/runs/paug1125; X38=$R/runs/exp38; E35=$R/runs/e35; E=$R/runs/exp42
mkdir -p $E/a0 $E/a1/smoke $E/a1/fresh $E/b1
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
P23=qwen_Qwen3.5-0.8B_pretrained_saug
# ---------------------------------------------------------------- 1. B1 (CPU)
if [ ! -f $E/b1/wdelta.json ]; then
  echo "== $(date) B1 weight changes (CPU)"
  CUDA_VISIBLE_DEVICES= $PYQ pilot/wdelta_p.py --code $IB --qwen $QW --seed 2023 \
      --ckpt_pre $QPA/weights/${P23}_r{r}_s2023.pt \
      --ckpt_shuf $E35/weights/qwen_Qwen3.5-0.8B_shuffled_saug_r{r}_s2023.pt \
      --ckpt_rand $QPA/weights/qwen_Qwen3.5-0.8B_random_saug_r{r}_s2023.pt --out $E/b1/wdelta.json || echo "== FAIL B1"
fi
# ---------------------------------------------------------------- 2. A1 smoke
SMOKE_OK=1
for arm in frz lpft; do
  tag=qwen_Qwen3.5-0.8B_pretrained_${arm}_saug_r0_s2023
  if [ ! -f $E/a1/smoke/$tag.json ]; then
    ready; echo "== $(date) A1 smoke $arm"
    if [ $arm = frz ]; then extra="--freeze norms --lr 1e-3"; else extra="--lpft"; fi
    $PYQ pilot/qwen_run_v7.py --code $IB --qwen $QW --workdir $E/a1/smoke --init pretrained --round 0 --seed 2023 \
        --shift_aug 0.5 $extra --max_steps 20 --no_probes || echo "== FAIL A1 smoke $arm"
  fi
  [ -f $E/a1/smoke/$tag.json ] || SMOKE_OK=0
done
echo "== $(date) A1 smoke ok=$SMOKE_OK"
# ---------------------------------------------------------------- 3. A0 weight interpolation
a0() {   # a0 KIND SEED ROUND CKPT REF
  local out=$E/a0/wise_$1_s$2_r$3
  [ -f $out.json ] && { echo "== skip A0 $1 s$2 r$3 (done)"; return; }
  [ -f $4 ] && [ -f $5 ] || { echo "== FAIL A0 $1 s$2 r$3: missing $4 or $5"; return; }
  ready; echo "== $(date) A0 $1 s$2 r$3"
  $PYQ pilot/wise_p.py --code $IB --round $3 --seed $2 --qwen $QW --p $4 --init_kind $1 --ref_npz $5 \
      --out_prefix $out || echo "== FAIL A0 $1 s$2 r$3"
}
for r in 0 1 2 3; do
  a0 pretrained 2023 $r $QPA/weights/${P23}_r${r}_s2023.pt $QPA/fresh/fresh_paug_pretrained_r$r.npz
done
for s in 2024 2025; do for r in 0 1 2 3; do
  a0 pretrained $s $r $X38/ManyRx/weights/${P23}_r${r}_s$s.pt $X38/fresh/fresh_paug_ManyRx_s${s}_r$r.npz
done; done
for r in 0 1 2 3; do
  a0 shuffled 2023 $r $E35/weights/qwen_Qwen3.5-0.8B_shuffled_saug_r${r}_s2023.pt $E35/fresh/fresh_shuf_r$r.npz
done
echo "== $(date) A0_DONE"
# ---------------------------------------------------------------- 4. A1 pilot (fold 0)
if [ $SMOKE_OK = 1 ]; then
  for arm in frz lpft; do
    tag=qwen_Qwen3.5-0.8B_pretrained_${arm}_saug_r0_s2023
    if [ -f $E/a1/$tag.json ]; then echo "== skip A1 $arm train (done)"; else
      ready; echo "== $(date) A1 $arm train"
      if [ $arm = frz ]; then extra="--freeze norms --lr 1e-3"; else extra="--lpft"; fi
      $PYQ pilot/qwen_run_v7.py --code $IB --qwen $QW --workdir $E/a1 --init pretrained --round 0 --seed 2023 \
          --shift_aug 0.5 $extra || echo "== FAIL A1 $arm train"
    fi
    f=$E/a1/fresh/fresh_${arm}_r0.npz
    [ -f $f ] && { echo "== skip A1 $arm fresh (done)"; continue; }
    [ -f $E/a1/weights/$tag.pt ] || { echo "== no A1 $arm weights: skip fresh"; continue; }
    ready; echo "== $(date) A1 $arm fresh"
    $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round 0 --seed 2023 --qwen $QW --p $E/a1/weights/$tag.pt \
        --expect_json $E/a1/$tag.json --out $f || echo "== FAIL A1 $arm fresh"
  done
else
  echo "== A1 smoke failed: A1 pilot skipped"
fi
echo "== $(date) EXP42_DONE"
