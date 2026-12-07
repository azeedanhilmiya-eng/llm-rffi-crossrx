#!/bin/bash
# 2026-11-24 (user: "现在先做 D 和 M2 吧"): experiment 28 (pre-registered in 千问实验记录.md). ASKNet (authors' WiSig
# code and settings) trained with the training-time random-shift augmentation of aug_run.py, ManyRx, seeds
# 2023-2025, folds 0-3; CR / CRD as run_fair_blseeds.sh (train CRD, test CR with the same checkpoint); then
# bl_fsr.py on every checkpoint. Small model: runs next to run_week1124.sh (waits for >= 5 GB free GPU memory).
# A 1-epoch smoke test runs first (separate work directory); a failed smoke stops the queue. Nothing is overwritten.
#   usage (in R/pilot): nohup bash run_aug1124.sh >> ../logs/aug1124.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1
echo "== $(date) start"; md5sum pilot/aug_run.py pilot/run_aug1124.sh pilot/bl_fsr.py baselines/hook/cp_ckpt.py
PYB=$R/env/rffi/bin/python
B=$R/baselines; IB=$B/train/IB-RFF; AK=$B/train/ASKNet-RFF/WiSig; HOOK=$B/hook
W=$B/runs_asknet_aug; O=$R/runs/week1124_aug; L=$O/logs; mkdir -p $W $L $O/smoke
ready_small() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 5000 ] && break
    echo "== $(date) GPU memory free ${free} MiB, waiting 5 min"; sleep 300
  done
}
acc_of() { grep -a "Test Accuracy" "$1" 2>/dev/null | tail -1 | awk '{printf "%.2f", $3 * 100}'; }
if ! grep -aq "Test Accuracy" $L/smoke.log 2>/dev/null; then
  ready_small; echo "== $(date) smoke (1 epoch, fold 0, seed 2023)"
  (cd $O/smoke && $PYB $R/pilot/aug_run.py --code $AK -- --dataset_name ManyRx --exp CRD --test_round 0 \
      --code_state train_test --seed 2023 --gpu 0 --epochs 1 > $L/smoke.log 2>&1)
  grep -a "\[aug\]\|Test Accuracy" $L/smoke.log
  grep -aq "Test Accuracy" $L/smoke.log && grep -aq "training packets shifted" $L/smoke.log \
      || { echo "== FAIL smoke: stop"; tail -5 $L/smoke.log; exit 1; }
fi
for s in 2023 2024 2025; do
  for r in 0 1 2 3; do
    t="date1_2_round${r}_seed${s}_ps64_d128_mlp2.0.pth"
    if grep -aq "Test Accuracy" $L/AKaug_s${s}_r${r}_CR.log 2>/dev/null; then echo "== skip AKaug s$s r$r (done)"; else
      ready_small; echo "== $(date) AKaug s$s r$r"
      (cd $W && $PYB $R/pilot/aug_run.py --code $AK -- --dataset_name ManyRx --exp CRD --test_round $r \
          --code_state train_test --seed $s --gpu 0 > $L/AKaug_s${s}_r${r}_CRD.log 2>&1) || echo "== FAIL AKaug s$s r$r CRD"
      (cd $W && $PYB $HOOK/cp_ckpt.py swap weights ManyRx_CRD_ ManyRx_CR_ round${r}_seed$s > $L/AKaug_s${s}_r${r}_swap.log 2>&1) \
          || echo "== FAIL AKaug s$s r$r swap"
      (cd $W && $PYB $AK/main.py --dataset_name ManyRx --exp CR --test_round $r --code_state only_test --seed $s \
          --gpu 0 > $L/AKaug_s${s}_r${r}_CR.log 2>&1) || echo "== FAIL AKaug s$s r$r CR"
      echo "== $(date) AKaug s$s r$r CR $(acc_of $L/AKaug_s${s}_r${r}_CR.log) CRD $(acc_of $L/AKaug_s${s}_r${r}_CRD.log)"
    fi
    out=$O/asknetaug_s${s}_r$r.npz
    [ -f $out ] && { echo "== skip bl_fsr s$s r$r (done)"; continue; }
    ready_small
    $PYB pilot/bl_fsr.py --out $out --model asknet --code $AK --ib_code $IB --dataset ManyRx --round $r \
        --w_cr $W/weights/ManyRx_CR_$t --w_crd $W/weights/ManyRx_CRD_$t --log_cr $L/AKaug_s${s}_r${r}_CR.log \
        --log_crd $L/AKaug_s${s}_r${r}_CRD.log > $L/blfsr_s${s}_r$r.log 2>&1 || { echo "== FAIL bl_fsr s$s r$r"; tail -3 $L/blfsr_s${s}_r$r.log; }
  done
done
ls -la $O; echo "== $(date) AUG1124_DONE"
