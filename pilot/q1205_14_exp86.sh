#!/bin/bash
# 2026-12-07 17:5x (experiment 86, pre-registered in 千问实验记录.md at 17:53; user "补种子和 ManySig"): B2 = TinyB + M2 (arm P,
# 9 copies, per-copy cross-entropy) for ManyRx seeds 2024, 2025 and ManySig seeds 2023-2025, 4 folds each (20 runs); the M2
# strength of every (dataset, fold, seed) is experiment 78's inner-rule delta (5 -> |s| 1-5, 10 -> 1-10, 20 -> 3-20, 40 -> 6-40,
# 80 -> 12-80). Guards first (compared locally by exp86_eval.py): G1 = B2 ManyRx seed 2023 fold 0 again (experiment 80),
# G2 = B0 ManySig seed 2023 fold 0 again (experiment 69). small_run25.py; every run skips when its json exists; nothing is deleted
# or overwritten. Run by pilot/queue_1205.sh.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) exp86 start"
md5sum pilot/q1205_14_exp86.sh pilot/small_run25.py pilot/exp80_modules2.py pilot/exp82_modules.py pilot/exp84_modules.py
[ "$(md5sum pilot/small_run25.py | cut -c1-8)" = 90f80274 ] || { echo "== small_run25.py is not 90f80274: stop"; exit 1; }
[ "$(md5sum pilot/exp80_modules2.py | cut -c1-8)" = b81385da ] || { echo "== exp80_modules2.py is not b81385da: stop"; exit 1; }
[ "$(md5sum pilot/exp82_modules.py | cut -c1-8)" = fc527926 ] || { echo "== exp82_modules.py is not fc527926: stop"; exit 1; }
[ "$(md5sum pilot/exp84_modules.py | cut -c1-8)" = 18bca670 ] || { echo "== exp84_modules.py is not 18bca670: stop"; exit 1; }
while pgrep -f "pilot/small_run|pilot/lora_run|pilot/shen_lora|pilot/exp81_measure" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp86
mkdir -p $E/guard $E/ManyRx $E/ManySig
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
delta() {  # $1 dataset, $2 seed, $3 fold -> experiment 78's selected delta
  local -a v
  case "$1:$2" in
    ManyRx:2023) v=(10 40 20 20);; ManyRx:2024) v=(80 10 10 20);; ManyRx:2025) v=(10 10 20 20);;
    ManySig:2023) v=(5 20 20 5);; ManySig:2024) v=(10 5 10 80);; ManySig:2025) v=(10 40 80 5);;
  esac
  echo "${v[$3]}"
}
rng() { case $1 in 5) echo "1 5";; 10) echo "1 10";; 20) echo "3 20";; 40) echo "6 40";; 80) echo "12 80";; esac; }
run_b2() {  # $1 dataset, $2 seed, $3 fold, $4 workdir
  set -- "$1" "$2" "$3" "$4" $(rng "$(delta "$1" "$2" "$3")")
  t="smallP_$1_d64_noaug_osup_pk9sr$5-$6_r$3_s$2"
  if [ -f "$4/$t.json" ]; then echo "== skip $t (done)"; return; fi
  ready; echo "== $(date) run $t"
  $PYQ pilot/small_run25.py --code $IB --dataset "$1" --shift_aug 0 --warmup 200 --seed "$2" --arm P --orbit_loss sup \
    --phs_min "$5" --phs_max "$6" --workdir "$4" --round "$3" || echo "== FAIL $t"
}
run_b0() {  # $1 dataset, $2 seed, $3 fold, $4 workdir
  t="smallT_$1_d64_noaug_r$3_s$2"
  if [ -f "$4/$t.json" ]; then echo "== skip $t (done)"; return; fi
  ready; echo "== $(date) run $t"
  $PYQ pilot/small_run25.py --code $IB --dataset "$1" --shift_aug 0 --warmup 200 --seed "$2" --arm T --workdir "$4" --round "$3" || echo "== FAIL $t"
}
# guards (G1, G2)
run_b2 ManyRx 2023 0 $E/guard
run_b0 ManySig 2023 0 $E/guard
# the 20 new B2 runs
for s in 2024 2025; do for r in 0 1 2 3; do run_b2 ManyRx $s $r $E/ManyRx; done; done
for s in 2023 2024 2025; do for r in 0 1 2 3; do run_b2 ManySig $s $r $E/ManySig; done; done
echo "== $(date) EXP86_DONE"
