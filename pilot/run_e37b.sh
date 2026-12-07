#!/bin/bash
# 2026-11-26 re-run of run_e37.sh part B after the 03:30 out-of-memory failure (training held 17 GB): --attr_bs 4 instead of 16.
#   A  e37_phys.py (CPU, now): per-packet physics incl. DC leakage + tx 1/2/4 profiles;
#   B  qwen_lm_v20.py --stage attr: model B (qwen_lm_v5 selacc), tx-4 packets of CR / CRD, folds 0-3; starts after the
#      experiment-35 inference steps have ended (no qwen_lm_v19.py / p_mech35.py process) and >= 5000 MiB are free.
#      Fold 0 first; if it fails, the rest is skipped. Nothing is overwritten.
#   usage (in R/pilot): nohup bash run_e37b.sh >> ../logs/e37b.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_e37b.sh pilot/e37_phys.py pilot/qwen_lm_v20.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B; V5=$R/runs/qwen_lm_v5; E=$R/runs/e35
if [ ! -f $E/e37_phys.npz ]; then
  echo "== $(date) E37 A"; $PYQ pilot/e37_phys.py --code $IB --out $E/e37_phys.npz || echo "== FAIL E37 A"
fi
while pgrep -f "qwen_lm_v19\.py|p_mech35\.py" > /dev/null; do sleep 120; done
echo "== $(date) experiment-35 inference not running"
ready_small() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
for r in 0 1 2 3; do
  f=$E/attr_B_r$r.npz
  [ -f $f ] && { echo "== skip attr r$r (done)"; continue; }
  ready_small; echo "== $(date) E37 B attr r$r"
  $PYQ pilot/qwen_lm_v20.py --code $IB --qwen $QW --seed 2023 --input freq --stage attr --workdir $E --round $r --eval_bs 32 \
      --attr_bs 4 --tag_extra Battr --init_from $V5/weights/lm_freq_sft_selacc_r${r}_s2023.pt \
      --expect_json $V5/lm_freq_sft_selacc_r${r}_s2023.json --attr_out $f \
      || { echo "== FAIL attr r$r"; [ $r = 0 ] && { echo "== fold 0 failed: stop"; break; }; }
done
ls -la $E | grep -E "e37|attr"; echo "== $(date) E37_DONE"
