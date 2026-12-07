#!/bin/bash
# 2026-11-23 (user: "桌面打开了，去做吧"): experiment 20 control 1 + the rest of experiment 19 (pre-registered in
# 千问实验记录.md). The main queue (run_fair_main.sh) stopped at 09:15 on 11-23 while training P seed 2025 fold 0
# (server restart); this queue does what is left, without re-running the main script (whose report step would
# rewrite the finished reports):
#   1. experiment 20, control 1: qwen_lm_v13.py --stage tta on B (v5, seed 2023), folds 0-3 -> tta_report.py;
#   2. experiment 19: P seed 2025 (qwen_run.py, folds 0-3) + fresh_ext2.py -> fair_report.py seed 2025 -> seeds_report.py.
# Every step skips when its output exists; nothing is overwritten.
#   usage (in R/pilot): nohup bash run_exp20.sh >> ../logs/exp20.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/qwen_lm_v13.py pilot/tta_report.py pilot/run_exp20.sh pilot/qwen_run.py \
    pilot/fresh_ext2.py pilot/fair_report.py pilot/seeds_report.py
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYB=$R/env/rffi/bin/python; PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
O=$R/runs/fair; RP=$O/reports; T=$O/tta; mkdir -p $T $O/p_s2025
V5=$R/runs/qwen_lm_v5; QP=$R/runs/qwen_pilot
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---- 1. control 1
for r in 0 1 2 3; do
  f=$T/tta_B_r$r.npz
  [ -f $f ] && { echo "== skip tta r$r (done)"; continue; }
  ready; echo "== $(date) tta r$r"
  $PYQ pilot/qwen_lm_v13.py --code $IB --qwen $QW --seed 2023 --input freq --stage tta --workdir $T --round $r \
      --init_from $V5/weights/lm_freq_sft_selacc_r${r}_s2023.pt --expect_json $V5/lm_freq_sft_selacc_r${r}_s2023.json \
      --expect_tol_pkts 3 --fresh_out $f || echo "== FAIL tta r$r"
done
if [ -f $T/tta_B_r3.npz ] && [ ! -f $RP/exp20_tta.json ]; then
  $PYB pilot/tta_report.py "$T/tta_B_r{r}.npz" $RP/exp20_tta.json > $RP/exp20_tta.txt 2>&1 && cat $RP/exp20_tta.txt \
      || { echo "== FAIL tta report"; tail -5 $RP/exp20_tta.txt; }
fi
echo "== $(date) EXP20_TTA_DONE"
# ---- 2. P seed 2025
s=2025
for r in 0 1 2 3; do
  if [ -f $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.json ]; then echo "== skip P s$s r$r (done)"; else
    ready; echo "== $(date) P train s$s r$r"
    $PYQ pilot/qwen_run.py --code $IB --qwen $QW --workdir $QP --init pretrained --round $r --seed $s || echo "== FAIL P train s$s r$r"
  fi
  f=$O/p_s$s/fresh_p_r$r.npz
  [ -f $f ] && { echo "== skip P fresh s$s r$r (done)"; continue; }
  [ -f $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.pt ] || { echo "== no P s$s r$r weights: skip"; continue; }
  ready; echo "== $(date) P fresh s$s r$r"
  $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round $r --seed $s --qwen $QW \
      --p $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.pt \
      --expect_json $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.json --out $f || echo "== FAIL P fresh s$s r$r"
done
if [ -f $O/p_s2025/fresh_p_r3.npz ] && [ ! -f $RP/manyrx_s2025.json ]; then
  $PYB pilot/fair_report.py --b "$O/b_s2025/fresh_B_r{r}.npz" --p "$O/p_s2025/fresh_p_r{r}.npz" \
      --bl fan="$O/manyrx/fan_s2025_r{r}.npz" --bl ibrff="$O/manyrx/ibrff_s2025_r{r}.npz" \
      --bl wavemlp="$O/manyrx/wavemlp_s2025_r{r}.npz" --bl asknet="$O/manyrx/asknet_s2025_r{r}.npz" \
      --label "exp 19 ManyRx seed 2025" --out $RP/manyrx_s2025.json > $RP/manyrx_s2025.txt 2>&1 && cat $RP/manyrx_s2025.txt \
      || echo "== FAIL report s2025"
  [ -f $RP/seeds.txt ] || { $PYB pilot/seeds_report.py $RP manyrx_s2023 manyrx_s2024 manyrx_s2025 > $RP/seeds.txt 2>&1; cat $RP/seeds.txt; }
fi
echo "== $(date) EXP20_ALL_DONE"
