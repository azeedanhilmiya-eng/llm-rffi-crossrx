#!/bin/bash
# 2026-11-23 (user: "登记并检验"). Experiment 22, held-out check on ManySig (pre-registered in 千问实验记录.md): waits for
# run_manysig_seeds.sh (experiment 21), then runs fsr_txaware.py (the fixed transmitter-aware rule) on the ManySig
# seed-2024 and seed-2025 outputs (B + 4 baselines; P = the ManySig P of seed 2023). Numpy only, no GPU.
#   usage (in R/pilot): nohup bash run_exp22.sh >> ../logs/exp22.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
echo "== $(date) start"; md5sum pilot/fsr_txaware.py pilot/run_exp22.sh
PYB=$R/env/rffi/bin/python; O=$R/runs/fair/manysig; RP=$R/runs/fair/reports
while pgrep -f "run_manysig_seeds.sh" > /dev/null; do sleep 300; done
echo "== $(date) run_manysig_seeds.sh has ended"
for s in 2024 2025; do
  ok=1
  for r in 0 1 2 3; do
    for m in fresh_B_s$s fan_s$s ibrff_s$s wavemlp_s$s asknet_s$s; do [ -f $O/${m}_r$r.npz ] || ok=0; done
    [ -f $O/fresh_p_r$r.npz ] || ok=0
  done
  [ $ok = 1 ] || { echo "== ManySig s$s: inputs missing, skipped"; continue; }
  [ -f $RP/exp22_manysig_s$s.json ] && { echo "== skip s$s (done)"; continue; }
  $PYB pilot/fsr_txaware.py --ref "$O/fresh_B_s${s}_r{r}.npz" --p "$O/fresh_p_r{r}.npz" --m B="$O/fresh_B_s${s}_r{r}.npz" \
      --m fan="$O/fan_s${s}_r{r}.npz" --m ibrff="$O/ibrff_s${s}_r{r}.npz" --m wavemlp="$O/wavemlp_s${s}_r{r}.npz" \
      --m asknet="$O/asknet_s${s}_r{r}.npz" --label "exp 22 held-out: ManySig seed $s" --out $RP/exp22_manysig_s$s.json \
      > $RP/exp22_manysig_s$s.txt 2>&1 && head -12 $RP/exp22_manysig_s$s.txt || { echo "== FAIL s$s"; tail -5 $RP/exp22_manysig_s$s.txt; }
done
echo "== $(date) EXP22_DONE"
