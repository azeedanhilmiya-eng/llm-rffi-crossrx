#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 72, pre-registered in 千问实验记录.md: the main model
# OPSR with the centred dispersion perturbation (OPSR-Q, |delta| 3-20). small_run18.py unchanged (md5 59bada87), folds 0-3.
#   reproduction: OPSR, ManyRx seed 2023, fold 0 (experiment 63 used small_run15.py: 96.07 / 94.42) -> runs/exp72/repro;
#   OPSR-Q: ManyRx and ManySig seeds 2023-2025; OPSR: ManySig seeds 2024, 2025 (the rest exist from experiments 63, 64).
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp72 start"
md5sum pilot/q1204_02_exp72.sh pilot/small_run18.py
[ "$(md5sum pilot/small_run18.py | cut -c1-8)" = 59bada87 ] || { echo "== small_run18.py is not 59bada87: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp72
mkdir -p $E/smoke $E/repro $E/ManySig $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
O="--arm O --orbit_max 20 --orbit_step 5 --warmup 200 --eval_bs 128 --orbit_loss sup --wd 1e-4 --label_smooth 0.1"
vargs() { case $1 in OPSR) echo "$O --shift_aug 0";; OPSRQ) echo "$O --shift_aug 0.5 --shift_mode quad";; esac; }
vtag() { case $1 in OPSR) echo noaug_m20s5_osup_reg;; OPSRQ) echo saug_quad_m20s5_osup_reg;; esac; }
if [ ! -f $E/smoke/smallO_ManySig_d64_$(vtag OPSRQ)_r0_s2023.json ]; then
  ready; echo "== $(date) exp72 smoke OPSRQ (ManySig)"
  $PYQ pilot/small_run18.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs OPSRQ) --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp72 smoke: stop"; exit 1; }
fi
echo "== $(date) exp72 smoke ok"
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed, $5 output folder (default $E/$1)
  d=${5:-$E/$1}; tag=smallO_${1}_d64_$(vtag $2)_r${3}_s${4}
  if [ -f $d/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag -> $d"
  $PYQ pilot/small_run18.py --code $IB --workdir $d --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
run1 ManyRx OPSR 0 2023 $E/repro
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx OPSRQ $r $s; done; done
for s in 2024 2025; do for r in 0 1 2 3; do run1 ManySig OPSR $r $s; done; done
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig OPSRQ $r $s; done; done
echo "== $(date) EXP72_DONE"
