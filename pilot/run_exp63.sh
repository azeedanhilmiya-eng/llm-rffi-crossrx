#!/bin/bash
# 2026-12-04 (user: "登记并跑"). Experiment 63, pre-registered in 千问实验记录.md (14:21): fair control and single-branch
# inference; small_run15.py. ManyRx, seed 2023.
#   training: TAR = TA + --wd 1e-4 --label_smooth 0.1;  OPSR = OPS + the same (report only).
#   evaluation only (--eval_from, weights of experiments 61 / 62): OPS-9 (fold 0: must reproduce experiment 62's OPS),
#   OPS-1 (only the unshifted branch), OPS-3 ({-5, 0, 5}), OP9-1 (OP9's weights, only the unshifted branch).
# Every step skips when its output exists; nothing is deleted or overwritten.
# usage (in R):  nohup bash pilot/run_exp63.sh >> logs/exp63.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"
md5sum pilot/run_exp63.sh pilot/small_run15.py pilot/diag_fan_errors.py
while pgrep -f "pilot/small_run|pilot/run_exp6[0-2]" > /dev/null; do echo "== $(date) another job is running, waiting 2 min"; sleep 120; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; E=$R/runs/exp63
mkdir -p $E/smoke $E/ManyRx $E/eval_OPS9 $E/eval_OPS1 $E/eval_OPS3 $E/eval_OP91
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 5 ] || { echo "== only ${avail} GB free on the project disk (need 5): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 20000 ] 2>/dev/null && break
    echo "== $(date) GPU busy or unreadable (${used}), waiting 5 min"; sleep 300
  done
}
TAR="--arm T --shift_aug 0.5 --warmup 200 --wd 1e-4 --label_smooth 0.1"
OPSR="--arm O --orbit_max 20 --orbit_step 5 --shift_aug 0 --warmup 200 --eval_bs 128 --orbit_loss sup --wd 1e-4 --label_smooth 0.1"
EV="--arm O --shift_aug 0 --warmup 200 --eval_bs 128"
W62="$R/runs/exp62/ManyRx/weights/smallO_ManyRx_d64_noaug_m20s5_osup_r{r}_s{seed}.pt"
W61="$R/runs/exp61/ManyRx/weights/smallO_ManyRx_d64_noaug_m20s5_r{r}_s{seed}.pt"
run1() {  # $1 dataset, $2 workdir, $3 args, $4 tag prefix, $5 fold, $6 seed
  tag=${4}_r${5}_s${6}
  if [ -f $2/$tag.json ]; then echo "== skip $tag (done)"; return; fi
  ready; echo "== $(date) run $tag ($1)"
  $PYQ pilot/small_run15.py --code $IB --workdir $2 --dataset $1 $3 --round $5 --seed $6 || echo "== FAIL $tag"
}
for v in TAR OPSR; do
  if [ $v = TAR ]; then A=$TAR; T=smallT_ManyRx_d64_saug_reg; else A=$OPSR; T=smallO_ManyRx_d64_noaug_m20s5_osup_reg; fi
  if [ ! -f $E/smoke/${T}_r0_s2023.json ]; then
    ready; echo "== $(date) exp63 smoke $v"
    $PYQ pilot/small_run15.py --code $IB --workdir $E/smoke --dataset ManyRx $A --round 0 --seed 2023 --max_steps 20 || { echo "== FAIL exp63 smoke $v: stop"; exit 1; }
  fi
done
echo "== $(date) exp63 smoke ok"
run1 ManyRx $E/eval_OPS9 "$EV --orbit_max 20 --orbit_step 5 --orbit_loss sup --eval_from $W62" smallO_ManyRx_d64_noaug_m20s5_osup_ev 0 2023
$PYQ - $E/eval_OPS9/probs_smallO_ManyRx_d64_noaug_m20s5_osup_ev_r0_s2023.npz $R/runs/exp62/ManyRx/probs_smallO_ManyRx_d64_noaug_m20s5_osup_r0_s2023.npz << 'PY' || { echo "== $(date) FAIL: OPS-9 does not reproduce experiment 62: stop"; exit 1; }
import numpy as np, sys
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert np.array_equal(a["label"], b["label"]) and np.array_equal(a["cond"], b["cond"]) and np.array_equal(a["unit"], b["unit"])
pa, pb = a["probs"].astype(np.float32), b["probs"].astype(np.float32)
d, same = float(np.abs(pa - pb).max()), bool((pa.argmax(1) == pb.argmax(1)).all())
print(f"== OPS-9 reproduction (fold 0): max |dp| {d:.4g}, argmax identical {same}")
sys.exit(0 if (d <= 0.01 and same) else 1)
PY
for r in 0 1 2 3; do
  run1 ManyRx $E/eval_OPS1 "$EV --orbit_max 0 --orbit_step 1 --orbit_loss sup --eval_from $W62" smallO_ManyRx_d64_noaug_m0s1_osup_ev $r 2023
  run1 ManyRx $E/eval_OPS3 "$EV --orbit_max 5 --orbit_step 5 --orbit_loss sup --eval_from $W62" smallO_ManyRx_d64_noaug_m5s5_osup_ev $r 2023
  run1 ManyRx $E/eval_OP91 "$EV --orbit_max 0 --orbit_step 1 --eval_from $W61" smallO_ManyRx_d64_noaug_m0s1_ev $r 2023
done
echo "== $(date) evaluation-only runs done"
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$TAR" smallT_ManyRx_d64_saug_reg $r 2023; done
for r in 0 1 2 3; do run1 ManyRx $E/ManyRx "$OPSR" smallO_ManyRx_d64_noaug_m20s5_osup_reg $r 2023; done
echo "== $(date) EXP63_DONE"
