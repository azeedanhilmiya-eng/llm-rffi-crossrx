#!/bin/bash
# 2026-12-02 (user: "写代码"). Experiment 44, pre-registered in 千问实验记录.md (2026-12-02 14:00): where in the decoder
# the transferable pretrained structure of P sits. ManyRx, seed 2023, --shift_aug 0.5, --no_probes. Order:
#   0. init check of qwen_run_v9.py (CPU): v8's checks for all 8 groups, (e) the two new DeltaNet groups (90 tensors
#      each, disjoint, together = deltanet), (f) v9 == v8 for none and v8's five groups - stop if it fails;
#   1. smoke: v9 --keep_pretrained deltanet_first_half, 20 steps - stop if it fails;
#   2. B: fold 0, keep deltanet_first_half and deltanet_second_half (v9), each followed by fresh_ext2.py;
#   3. C: mech_p3.py self-check on experiment 30's fold-0 P checkpoints against runs/mech1124/p_r0.npz (no output file
#      if it fails -> C skipped); then the fold-0 checkpoints (pretrained, shuffled, experiment 43's five, B's two);
#   4. A: folds 1-3, keep deltanet and first_half (qwen_run_v8.py unchanged), each followed by fresh_ext2.py.
# The folds 1-3 of deltanet_first_half (only if B supports the guess) are started separately after the local verdict.
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R/pilot):
#   nohup bash run_exp44.sh >> ../logs/exp44.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"
md5sum pilot/run_exp44.sh pilot/qwen_run_v9.py pilot/qwen_run_v8.py pilot/fresh_ext2.py pilot/mech_p3.py pilot/mech_common.py \
    pilot/fresh_data2.py pilot/resync_eval.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -2
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp44; E43=$R/runs/exp43; QPA=$R/runs/paug1125; E35=$R/runs/e35; QP=$R/runs/qwen_pilot
mkdir -p $E/smoke $E/fresh $E/mech
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
train_fresh() {   # $1 = training script, $2 = keep group, $3 = fold
  local tag=qwen_Qwen3.5-0.8B_shuffled_keep-$2_saug_r$3_s2023 f=$E/fresh/fresh_keep-$2_r$3.npz
  if [ -f $E/$tag.json ]; then echo "== skip $2 r$3 train (done)"; else
    ready; echo "== $(date) train keep $2 r$3 ($1)"
    $PYQ pilot/$1 --code $IB --qwen $QW --workdir $E --init shuffled --keep_pretrained $2 --round $3 --seed 2023 \
        --shift_aug 0.5 --no_probes || echo "== FAIL train $2 r$3"
  fi
  [ -f $f ] && { echo "== skip $2 r$3 fresh (done)"; return; }
  [ -f $E/weights/$tag.pt ] || { echo "== no weights for $2 r$3: skip fresh"; return; }
  ready; echo "== $(date) fresh $2 r$3"
  $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round $3 --seed 2023 --qwen $QW --p $E/weights/$tag.pt \
      --expect_json $E/$tag.json --out $f || echo "== FAIL fresh $2 r$3"
}
# ---------------------------------------------------------------- 0. init check (CPU)
if [ ! -f $E/init_check_v9.json ]; then
  echo "== $(date) init check v9 (CPU)"
  CUDA_VISIBLE_DEVICES= $PYQ pilot/qwen_run_v9.py --code $IB --qwen $QW --workdir $E/smoke --init shuffled --round 0 \
      --seed 2023 --init_check $E/init_check_v9.json || { echo "== FAIL init check: stop"; exit 1; }
fi
[ -f $E/init_check_v9.json ] || { echo "== init_check_v9.json missing: stop"; exit 1; }
# ---------------------------------------------------------------- 1. smoke
tag=qwen_Qwen3.5-0.8B_shuffled_keep-deltanet_first_half_saug_r0_s2023
if [ ! -f $E/smoke/$tag.json ]; then
  ready; echo "== $(date) smoke keep deltanet_first_half"
  $PYQ pilot/qwen_run_v9.py --code $IB --qwen $QW --workdir $E/smoke --init shuffled --keep_pretrained deltanet_first_half \
      --round 0 --seed 2023 --shift_aug 0.5 --max_steps 20 --no_probes || { echo "== FAIL smoke: stop"; exit 1; }
fi
[ -f $E/smoke/$tag.json ] || { echo "== smoke json missing: stop"; exit 1; }
echo "== $(date) smoke ok"
# ---------------------------------------------------------------- 2. B: fold-0 pilots (v9)
for k in deltanet_first_half deltanet_second_half; do train_fresh qwen_run_v9.py $k 0; done
echo "== $(date) B_DONE"
# ---------------------------------------------------------------- 3. C: periodic attention (fold 0, inference only)
if [ ! -f $E/mech/selfcheck_p_r0.npz ]; then
  ready; echo "== $(date) C self-check on experiment 30's fold-0 P checkpoints"
  $PYQ pilot/mech_p3.py --code $IB --qwen $QW --round 0 --m pre=$QP/weights/qwen_Qwen3.5-0.8B_pretrained_r0_s2023.pt \
      --m rand=$QP/weights/qwen_Qwen3.5-0.8B_random_r0_s2023.pt --ref $R/runs/mech1124/p_r0.npz \
      --out $E/mech/selfcheck_p_r0.npz || echo "== FAIL C self-check"
fi
if [ -f $E/mech/selfcheck_p_r0.npz ]; then
  if [ ! -f $E/mech/mech44_r0.npz ]; then
    M=""
    add() { if [ -f "$2" ] && [ -f "$3" ]; then M="$M --m $1=$2=$3"; else echo "== C: $1 left out (missing $2 or $3)"; fi; }
    add pretrained $QPA/weights/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.pt $QPA/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.json
    add shuffled $E35/weights/qwen_Qwen3.5-0.8B_shuffled_saug_r0_s2023.pt $E35/qwen_Qwen3.5-0.8B_shuffled_saug_r0_s2023.json
    for k in mlp deltanet full_attn first_half second_half; do
      add keep-$k $E43/weights/qwen_Qwen3.5-0.8B_shuffled_keep-${k}_saug_r0_s2023.pt $E43/qwen_Qwen3.5-0.8B_shuffled_keep-${k}_saug_r0_s2023.json
    done
    for k in deltanet_first_half deltanet_second_half; do
      add keep-$k $E/weights/qwen_Qwen3.5-0.8B_shuffled_keep-${k}_saug_r0_s2023.pt $E/qwen_Qwen3.5-0.8B_shuffled_keep-${k}_saug_r0_s2023.json
    done
    ready; echo "== $(date) C mech:$M"
    $PYQ pilot/mech_p3.py --code $IB --qwen $QW --round 0 $M --out $E/mech/mech44_r0.npz || echo "== FAIL C mech"
  fi
else
  echo "== C self-check output missing (failed): C skipped"
fi
echo "== $(date) C_DONE"
# ---------------------------------------------------------------- 4. A: folds 1-3 (v8 unchanged)
for r in 1 2 3; do
  for k in deltanet first_half; do train_fresh qwen_run_v8.py $k $r; done
done
echo "== $(date) EXP44_DONE"
