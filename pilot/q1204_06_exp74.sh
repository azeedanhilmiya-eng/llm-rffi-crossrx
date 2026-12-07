#!/bin/bash
# 2026-12-04 (user: "你尽量把九小时跑满，把我们需要的验证都跑上"). Experiment 74, pre-registered in 千问实验记录.md: seeds 2026 and
# 2027 for the arms of experiments 69, 70, 72, 73 on ManyRx and ManySig, folds 0-3:
#   T0, TAc20, TQ20, TQ40 (small_run18.py, md5 59bada87), TPh20, TMag6 (small_run19.py, md5 0e27aee6), OPSR, OPSR-Q
#   (small_run18.py). Order: ManyRx arm T, ManySig arm T, ManySig arm O, ManyRx arm O.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp74 start"
md5sum pilot/q1204_06_exp74.sh pilot/small_run18.py pilot/small_run19.py
[ "$(md5sum pilot/small_run18.py | cut -c1-8)" = 59bada87 ] || { echo "== small_run18.py is not 59bada87: stop"; exit 1; }
[ "$(md5sum pilot/small_run19.py | cut -c1-8)" = 0e27aee6 ] || { echo "== small_run19.py is not 0e27aee6: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp74
mkdir -p $E/ManySig $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
Q="--arm T --shift_aug 0.5 --shift_mode quad --warmup 200"
O="--arm O --orbit_max 20 --orbit_step 5 --warmup 200 --eval_bs 128 --orbit_loss sup --wd 1e-4 --label_smooth 0.1"
vargs() { case $1 in T0) echo "--arm T --shift_aug 0 --warmup 200";; TAc20) echo "--arm T --shift_aug 0.5 --shift_mode circ --warmup 200";;
          TQ20) echo "$Q";; TQ40) echo "$Q --shift_min 6 --shift_max 40";;
          TPh20) echo "--arm T --shift_aug 0.5 --shift_mode phs --warmup 200";; TMag6) echo "--arm T --shift_aug 0.5 --shift_mode mag --mag_db 6 --warmup 200";;
          OPSR) echo "$O --shift_aug 0";; OPSRQ) echo "$O --shift_aug 0.5 --shift_mode quad";; esac; }
vtag() { case $1 in T0) echo smallT_d64_noaug;; TAc20) echo smallT_d64_saug_circ;; TQ20) echo smallT_d64_saug_quad;;
          TQ40) echo smallT_d64_saug_quad_sr6-40;; TPh20) echo smallT_d64_saug_phs;; TMag6) echo smallT_d64_saug_mag6;;
          OPSR) echo smallO_d64_noaug_m20s5_osup_reg;; OPSRQ) echo smallO_d64_saug_quad_m20s5_osup_reg;; esac; }
vscr() { case $1 in TPh20|TMag6) echo pilot/small_run19.py;; *) echo pilot/small_run18.py;; esac; }
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed
  t=$(vtag $2); tag=${t%%_*}_${1}_${t#*_}_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ $(vscr $2) --code $IB --workdir $E/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for s in 2026 2027; do for r in 0 1 2 3; do for v in T0 TAc20 TQ20 TQ40 TPh20 TMag6; do run1 ManyRx $v $r $s; done; done; done
for s in 2026 2027; do for r in 0 1 2 3; do for v in T0 TAc20 TQ20 TQ40 TPh20 TMag6; do run1 ManySig $v $r $s; done; done; done
for s in 2026 2027; do for r in 0 1 2 3; do for v in OPSR OPSRQ; do run1 ManySig $v $r $s; done; done; done
for s in 2026 2027; do for r in 0 1 2 3; do for v in OPSR OPSRQ; do run1 ManyRx $v $r $s; done; done; done
echo "== $(date) EXP74_DONE"
