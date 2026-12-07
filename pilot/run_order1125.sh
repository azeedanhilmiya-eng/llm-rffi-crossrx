#!/bin/bash
# 2026-11-25 (user: "登记并跑时域P加增强的实验，夹在队列一最后一折的后面"): takes over from run_order1124.sh (whose bash
# process is stopped; its running python step is left alone). Order:
#   1. wait for the running qwen_lm_v16.py step (B-aug fold 1 training);
#   2. B-aug folds 0-3 (experiment 29; the same commands as run_order1124.sh; done steps are skipped);
#   3. experiment 33: qwen_run_v3.py --shift_aug 0.5, 20-step smoke first, then --init pretrained folds 0-3 and
#      --init random folds 0-3, each followed by fresh_ext2.py (per-packet outputs);
#   4. bash pilot/run_week1124.sh (A3 time, A2 cls; A1 is skipped as done); 5. bash pilot/run_week1124b.sh (A4).
# Every step skips when its output exists; nothing is overwritten.
#   usage (in R/pilot): nohup bash run_order1125.sh >> ../logs/order1125.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_order1125.sh pilot/qwen_lm_v16.py pilot/qwen_run_v3.py pilot/fresh_ext2.py \
    pilot/run_week1124.sh pilot/run_week1124b.sh
while pgrep -f "pilot/qwen_lm_v16\.py" > /dev/null; do sleep 120; done
echo "== $(date) running B-aug step has ended"
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
W=$R/runs/week1124; QPA=$R/runs/paug1125; mkdir -p $W/fresh $QPA/fresh $QPA/smoke
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
s=2023
# ---------------------------------------------------------------- 2. B-aug (experiment 29), as run_order1124.sh
T=lm_freq_sft_saug_selacc
for r in 0 1 2 3; do
  if [ -f $W/${T}_r${r}_s$s.json ]; then echo "== skip saug r$r train (done)"; else
    ready; echo "== $(date) saug r$r train"
    $PYQ pilot/qwen_lm_v16.py --code $IB --qwen $QW --seed $s --input freq --shift_aug 0.5 --select acc --tag_extra selacc \
        --workdir $W --round $r || echo "== FAIL saug r$r train"
  fi
  f=$W/fresh/fresh_saug_r$r.npz
  [ -f $f ] && { echo "== skip saug r$r fresh (done)"; continue; }
  [ -f $W/weights/${T}_r${r}_s$s.pt ] || { echo "== no saug r$r weights: skip fresh"; continue; }
  ready; echo "== $(date) saug r$r fresh"
  $PYQ pilot/qwen_lm_v16.py --code $IB --qwen $QW --seed $s --input freq --stage fresh --workdir $W --round $r \
      --init_from $W/weights/${T}_r${r}_s$s.pt --expect_json $W/${T}_r${r}_s$s.json --expect_tol_pkts 3 \
      --fresh_out $f || echo "== FAIL saug r$r fresh"
done
echo "== $(date) ARM_saug_DONE"
# ---------------------------------------------------------------- 3. experiment 33: P + shift augmentation
if [ ! -f $QPA/smoke/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s$s.json ]; then
  ready; echo "== $(date) P-aug smoke"
  $PYQ pilot/qwen_run_v3.py --code $IB --qwen $QW --workdir $QPA/smoke --init pretrained --round 0 --seed $s --shift_aug 0.5 \
      --max_steps 20 --no_probes || echo "== FAIL P-aug smoke"
fi
if [ -f $QPA/smoke/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s$s.json ]; then
  for init in pretrained random; do
    for r in 0 1 2 3; do
      tag=qwen_Qwen3.5-0.8B_${init}_saug_r${r}_s$s
      if [ -f $QPA/$tag.json ]; then echo "== skip P-aug $init r$r train (done)"; else
        ready; echo "== $(date) P-aug $init r$r train"
        $PYQ pilot/qwen_run_v3.py --code $IB --qwen $QW --workdir $QPA --init $init --round $r --seed $s --shift_aug 0.5 \
            || echo "== FAIL P-aug $init r$r train"
      fi
      f=$QPA/fresh/fresh_paug_${init}_r$r.npz
      [ -f $f ] && { echo "== skip P-aug $init r$r fresh (done)"; continue; }
      [ -f $QPA/weights/$tag.pt ] || { echo "== no P-aug $init r$r weights: skip fresh"; continue; }
      ready; echo "== $(date) P-aug $init r$r fresh"
      $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round $r --seed $s --qwen $QW --p $QPA/weights/$tag.pt \
          --expect_json $QPA/$tag.json --out $f || echo "== FAIL P-aug $init r$r fresh"
    done
    echo "== $(date) ARM_paug_${init}_DONE"
  done
else
  echo "== P-aug smoke failed: experiment 33 skipped"
fi
# ---------------------------------------------------------------- 4-5. the rest of the week's queue
echo "== $(date) handing over to run_week1124.sh"; bash pilot/run_week1124.sh >> $R/logs/week1124.log 2>&1
echo "== $(date) handing over to run_week1124b.sh"; bash pilot/run_week1124b.sh >> $R/logs/week1124b.log 2>&1
echo "== $(date) ORDER1125_DONE"
