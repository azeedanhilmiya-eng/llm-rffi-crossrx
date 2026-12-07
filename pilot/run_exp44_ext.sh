#!/bin/bash
# 2026-12-02 (user: "打开了，重启"). Experiment 44 restart after the server reboot (~17:02, A fold 1 keep deltanet was
# interrupted at epoch 15 and left no output) plus B's extension, registered in 千问实验记录.md (2026-12-02 14:00) and
# triggered by the B verdict (2026-12-02 22:40, R first-half DeltaNet 1.16, second-half 0.01). Order:
#   1. run_exp44.sh unchanged (md5 f476e777): steps 0-3 skip because their outputs exist, A folds 1-3 continue;
#   2. B extension: keep deltanet_first_half folds 1-3 with qwen_run_v9.py, each followed by fresh_ext2.py.
#      ready() and train_fresh() are copied unchanged from run_exp44.sh (same commands, only fold and keep differ).
# Every step skips when its output exists; nothing is deleted or overwritten.   usage (in R):
#   nohup bash pilot/run_exp44_ext.sh >> logs/exp44.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
echo "== $(date) run_exp44_ext.sh start (restart after the server reboot)"
md5sum pilot/run_exp44_ext.sh
bash pilot/run_exp44.sh || { echo "== run_exp44.sh exited non-zero: stop"; exit 1; }
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp44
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
# ---------------------------------------------------------------- B extension: folds 1-3 (v9)
for r in 1 2 3; do train_fresh qwen_run_v9.py deltanet_first_half $r; done
echo "== $(date) EXP44_EXT_DONE"
