#!/bin/bash
# 2026-12-05 (user: "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"). Experiment 77, pre-registered in 千问实验记录.md:
# the two LoRa ingredients of experiment 76 on WiSig. small_run20.py (md5 2fd8c6b7 = small_run19.py + --awgn + arm C),
# folds 0-3, ManyRx and ManySig seeds 2023-2025: TN (T0 + AWGN 0-49 dB), TC (arm C, CIS input), TCN (arm C + AWGN),
# OPSRN (OPSR + AWGN). References T0 / OPSR come from experiments 63, 64, 68-70, 72.
# Every step skips when its output exists; nothing is deleted or overwritten. Run by pilot/queue_1204.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp77 start"
md5sum pilot/q1204_08_exp77.sh pilot/small_run20.py
[ "$(md5sum pilot/small_run20.py | cut -c1-8)" = 2fd8c6b7 ] || { echo "== small_run20.py is not 2fd8c6b7: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp77
mkdir -p $E/smoke $E/ManySig $E/ManyRx
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
O="--arm O --orbit_max 20 --orbit_step 5 --warmup 200 --eval_bs 128 --orbit_loss sup --wd 1e-4 --label_smooth 0.1 --shift_aug 0"
vargs() { case $1 in TN) echo "--arm T --shift_aug 0 --awgn 0,49 --warmup 200";; TC) echo "--arm C --shift_aug 0 --warmup 200";;
          TCN) echo "--arm C --shift_aug 0 --awgn 0,49 --warmup 200";; OPSRN) echo "$O --awgn 0,49";; esac; }
vtag() { case $1 in TN) echo smallT_d64_noaug_awgn0-49;; TC) echo smallC_d64_noaug;; TCN) echo smallC_d64_noaug_awgn0-49;;
          OPSRN) echo smallO_d64_noaug_m20s5_osup_awgn0-49_reg;; esac; }
OKV=""   # a failed smoke drops only that arm (e.g. a CIS bug must not stop the AWGN arms)
for v in TN TC TCN OPSRN; do
  t=$(vtag $v)
  if [ ! -f $E/smoke/${t%%_*}_ManySig_${t#*_}_r0_s2023.json ]; then
    ready; echo "== $(date) exp77 smoke $v (ManySig)"
    $PYQ pilot/small_run20.py --code $IB --workdir $E/smoke --dataset ManySig $(vargs $v) --round 0 --seed 2023 --max_steps 20 || echo "== FAIL exp77 smoke $v: this arm is dropped"
  fi
  [ -f $E/smoke/${t%%_*}_ManySig_${t#*_}_r0_s2023.json ] && OKV="$OKV $v"
done
echo "== $(date) exp77 smoke done; arms kept:$OKV"
run1() {  # $1 dataset, $2 arm, $3 fold, $4 seed
  case " $OKV " in *" $2 "*) ;; *) return;; esac
  t=$(vtag $2); tag=${t%%_*}_${1}_${t#*_}_r${3}_s${4}
  if [ -f $E/$1/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag"
  $PYQ pilot/small_run20.py --code $IB --workdir $E/$1 --dataset $1 $(vargs $2) --round $3 --seed $4 || echo "== FAIL $tag"
}
for v in TN TC TCN; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx $v $r $s; done; done; done
for v in TN TC TCN; do for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig $v $r $s; done; done; done
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManySig OPSRN $r $s; done; done
for s in 2023 2024 2025; do for r in 0 1 2 3; do run1 ManyRx OPSRN $r $s; done; done
echo "== $(date) EXP77_DONE"
