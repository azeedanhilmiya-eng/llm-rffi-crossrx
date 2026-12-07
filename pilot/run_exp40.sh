#!/bin/bash
# 2026-11-30 (user: "登记并写代码"). Experiment 40 pilot (pre-registered in 千问实验记录.md): ONE Qwen3.5-0.8B decoder
# co-trained on the spectral view (B's format) and the waveform view (P-aug's format), qwen_cotrain.py.
#   1. registered self-tests 1-4 (no training): B's / P-aug's ManyRx s2023 r0 checkpoints reproduced through the two
#      paths, validation detector fields = B's file, in-script "ours" = the reading from the per-window files;
#   2. smoke: 20 global steps, subsets of 512 windows;
#   3. the pilot fold: ManyRx seed 2023 fold 0, per-window outputs checked against B's file (--check_det).
# Every step skips when its output exists; nothing is overwritten or deleted. Any failure of 1-2 stops the queue.
# The pilot judgement (fresh packets only) is exp40_pilot_eval.py, run locally after download.
#   usage (in R/pilot): nohup bash run_exp40.sh >> ../logs/exp40.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_exp40.sh pilot/qwen_cotrain.py pilot/fresh_data2.py pilot/resync_eval.py \
    pilot/diag_fan_errors.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp40; mkdir -p $E/selftest $E/smoke $E/ManyRx
BF=$R/runs/qwen_lm_v11_fsrB/fresh_B_r0.npz
BW=$R/runs/qwen_lm_v5/weights/lm_freq_sft_selacc_r0_s2023.pt
BJ=$R/runs/qwen_lm_v5/lm_freq_sft_selacc_r0_s2023.json
PW=$R/runs/paug1125/weights/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.pt
PJ=$R/runs/paug1125/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.json
PF=$R/runs/paug1125/fresh/fresh_paug_pretrained_r0.npz
for f in $BF $BW $BJ $PW $PJ $PF; do [ -f "$f" ] || { echo "== missing $f: stop"; exit 1; }; done
echo "== all 6 reference files present"
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
# ---------------------------------------------------------------- 1. self-tests (registered)
ST=$E/selftest/selftest_cotrain_ManyRx_r0_s2023.json
if [ ! -f $ST ]; then
  ready; echo "== $(date) self-tests 1-4"
  $PYQ pilot/qwen_cotrain.py --stage selftest --code $IB --qwen $QW --workdir $E/selftest --round 0 --seed 2023 \
      --check_det $BF --selftest_b $BW --selftest_b_json $BJ --selftest_b_fresh $BF \
      --selftest_p $PW --selftest_p_json $PJ --selftest_p_fresh $PF || echo "== FAIL self-tests"
fi
[ -f $ST ] && $PYQ -c "import json,sys; sys.exit(0 if json.load(open('$ST'))['passed'] else 1)" \
    || { echo "== SELFTEST_FAIL: stop"; exit 1; }
echo "== $(date) SELFTEST_OK"
# ---------------------------------------------------------------- 2. smoke
SM=$E/smoke/cotrain_ManyRx_r0_s2023.json
if [ ! -f $SM ]; then
  ready; echo "== $(date) smoke"
  $PYQ pilot/qwen_cotrain.py --code $IB --qwen $QW --workdir $E/smoke --round 0 --seed 2023 --max_steps 20 \
      --eval_max 512 || echo "== FAIL smoke"
fi
[ -f $SM ] && [ -f $E/smoke/fresh_cotrain_ManyRx_r0_s2023.npz ] || { echo "== SMOKE_FAIL: stop"; exit 1; }
echo "== $(date) SMOKE_OK"
# ---------------------------------------------------------------- 3. the pilot fold
PJSON=$E/ManyRx/cotrain_ManyRx_r0_s2023.json
if [ -f $PJSON ]; then echo "== skip pilot (done)"; else
  ready; echo "== $(date) pilot ManyRx s2023 r0"
  $PYQ pilot/qwen_cotrain.py --code $IB --qwen $QW --workdir $E/ManyRx --round 0 --seed 2023 --check_det $BF \
      || echo "== FAIL pilot"
fi
echo "== $(date) EXP40_PILOT_DONE"
