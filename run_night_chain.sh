#!/bin/bash
# 2026-11-20 22:40 (user: "你把之后12小时的任务都安排上"). Runs AFTER run_kd_chain.sh (experiment 10, KD folds 0, 1).
# 1. Seed control (experiment 11): the v5 "selacc" setting (Qwen3.5-0.8B, lm_head kept, freq input, full fine-tuning,
#    selected by validation accuracy, no noise, no KD) with seed 2024, folds 0 and 1. Measures how much a plain re-run
#    with another seed moves CR / CRD, so the KD gain can be judged; also gives the 2-seed ensemble to compare with KD.
#    (Seed 2024 also changes the authors' 30 % validation split, as for FAN's seeds; CR / CRD sets are the same.)
# 2. Rule fixed in advance: if KD's mean (CR + CRD) / 2 gain over the v5 seed-2023 run on folds 0 and 1 is > 0, run
#    KD on folds 2 and 3 (teachers dumped as in run_kd_chain.sh); otherwise run the seed-2024 control on folds 2 and 3
#    (a second seed for the current main result).
# Same rules as before: waits for the GPU (< 4000 MiB used), checks disk space before each job.
#   usage (in R/pilot): nohup bash run_night_chain.sh > ../logs/night.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v8.py pilot/dump_ext.py pilot/run_night_chain.sh
while pgrep -f "run_kd_chain.sh" > /dev/null || pgrep -f "qwen_lm_v8.py" > /dev/null; do
  echo "== $(date) waiting for the KD chain"; sleep 300
done
echo "== $(date) KD chain finished"
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 4000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
PY=env/qwen/bin/python
V5=$R/runs/qwen_lm_v5/weights; V6=$R/runs/qwen_lm_v6/weights; QP=$R/runs/qwen_pilot/weights
FANW=$R/baselines/runs_align_ne/none/weights
W=$R/runs/qwen_lm_v8; KD=$W/teachers; mkdir -p "$KD"
COMMON="--code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B"
P8="$PY pilot/qwen_lm_v8.py $COMMON"
seed2024() { ready; echo "== $(date) seed 2024 sft select acc r$1"
  $P8 --seed 2024 --input freq --select acc --tag_extra selacc --workdir $W --round $1; }
kd_fold() {
  r=$1; ready; echo "== $(date) teachers r$r"
  $P8 --seed 2023 --input freq --stage dump --workdir $W --round $r --init_from $V5/lm_freq_sft_selacc_r${r}_s2023.pt \
      --dump_out $KD/teach_B_r$r.npz
  $P8 --seed 2023 --input tf --stage dump --workdir $W --round $r --init_from $V6/lm_tf_sft_selacc_r${r}_s2023.pt \
      --dump_out $KD/teach_T_r$r.npz
  $PY pilot/dump_ext.py --code $R/baselines/train/IB-RFF --round $r --seed 2023 \
      --p $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt --qwen $R/models/Qwen3.5-0.8B --p_out $KD/teach_P_r$r.npz \
      --fan $FANW --fan_out $KD/teach_F_r$r.npz
  T4="$KD/teach_B_r$r.npz,$KD/teach_T_r$r.npz,$KD/teach_P_r$r.npz,$KD/teach_F_r$r.npz"
  for f in ${T4//,/ }; do [ -f "$f" ] || { echo "== TEACHER_MISSING $f"; return 1; }; done
  ready; echo "== $(date) kd sft select acc r$r"
  $P8 --seed 2023 --input freq --select acc --kd "$T4" --tag_extra selacc_kd --workdir $W --round $r
}
# ---- 1. seed control, folds 0 and 1
seed2024 0
seed2024 1
# ---- 2. the rule fixed in advance
GAIN=$($PY - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]; d = []
for r in (0, 1):
    a = f"{R}/runs/qwen_lm_v5/lm_freq_sft_selacc_r{r}_s2023.json"; b = f"{R}/runs/qwen_lm_v8/lm_freq_sft_selacc_kd_r{r}_s2023.json"
    if not (os.path.exists(a) and os.path.exists(b)):
        print("NA"); sys.exit(0)
    acc = lambda f: [json.load(open(f))["res"][f"r{r}_s2023"]["cond"][c]["acc"] for c in ("CR", "CRD")]
    d += [x - y for x, y in zip(acc(b), acc(a))]
print(f"{sum(d) / len(d):.3f}")
PYEOF
)
echo "== $(date) KD mean gain on folds 0-1 (CR and CRD): $GAIN"
if [ "$GAIN" != "NA" ] && awk "BEGIN{exit !($GAIN > 0)}"; then
  echo "== rule: KD helped -> KD on folds 2 and 3"
  kd_fold 2; kd_fold 3
else
  echo "== rule: KD did not help (or no result) -> seed-2024 control on folds 2 and 3"
  seed2024 2; seed2024 3
fi
echo "== $(date) NIGHT_DONE"
