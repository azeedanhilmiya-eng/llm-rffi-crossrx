#!/bin/bash
# 2026-11-29 (user: "登记吧，按这个顺序来" / "现在写并接上"). Experiment 39 (pre-registered in 千问实验记录.md): the
# unified spectral reader U = qwen_run_v6.py --input freq (P's architecture and recipe on B's centred-FFT input, no
# shift augmentation; reported state = lowest validation loss; the highest-validation-accuracy state of the same run
# is kept too, --accbest 1, report only), --no_probes (diagnostic probes are not part of experiment 39). Every
# checkpoint (both states) is followed by fresh_u.py --input freq: per-window outputs, detector fields and the
# re-synchronised reading, with the detector fields checked against B's file of the same dataset / seed / fold.
# Waits until run_exp38.sh has finished. Then:
#   0. registered self-tests (skipped when their output exists, e.g. run by hand before): fresh_u.py --input time on
#      experiment 38's ManySig s2023 r0 P-aug checkpoint must reproduce fresh_ext2.py's logits exactly (--same_as)
#      and B's detector fields (--check_det);
#   1. ManySig 20-step smoke of the freq path (train with --accbest 1, then fresh_u.py on both states, checks on);
#   2. ManyRx seeds 2023, 2024, 2025, folds 0-3 (the registered non-inferiority criterion);
#   3. ManySig seeds 2023, 2024, 2025, folds 0-3 (report only).
# Every step skips when its output exists; nothing is overwritten or deleted. Analysis (numpy) afterwards, not here.
#   usage (in R/pilot): nohup bash run_exp39.sh >> ../logs/exp39.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"; md5sum pilot/run_exp39.sh pilot/qwen_run_v6.py pilot/fresh_u.py pilot/fresh_data2.py \
    pilot/resync_eval.py pilot/diag_fan_errors.py
PYQ=$R/env/qwen/bin/python; IB=$R/baselines/train/IB-RFF; QW=$R/models/Qwen3.5-0.8B
E=$R/runs/exp39; mkdir -p $E/fresh $E/smoke $E/selftest
bfile() {   # bfile DATASET SEED ROUND -> B's per-window file (qwen_lm_v11 / v12 --stage fresh) of the same split
  case "$1_$2" in
    ManyRx_2023)  echo "$R/runs/qwen_lm_v11_fsrB/fresh_B_r${3}.npz" ;;
    ManyRx_*)     echo "$R/runs/fair/b_s${2}/fresh_B_r${3}.npz" ;;
    ManySig_2023) echo "$R/runs/fair/manysig/fresh_B_r${3}.npz" ;;
    ManySig_*)    echo "$R/runs/fair/manysig/fresh_B_s${2}_r${3}.npz" ;;
  esac
}
miss=0
for ds in ManyRx ManySig; do for s in 2023 2024 2025; do for r in 0 1 2 3; do
  f=$(bfile $ds $s $r); [ -f "$f" ] || { echo "== missing B file $f"; miss=1; }
done; done; done
[ $miss = 0 ] || { echo "== B files missing: stop"; exit 1; }
echo "== all 24 B files present"
while pgrep -f "bash run_exp38.sh" > /dev/null; do sleep 300; done
echo "== $(date) run_exp38.sh has ended; $(grep -ac EXP38_DONE $R/logs/exp38.log) EXP38_DONE line(s) in its log"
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
# ---------------------------------------------------------------- 0. self-tests (registered)
T=$E/selftest/selftest_time_ManySig_s2023_r0.npz
P38=$R/runs/exp38/ManySig/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023
if [ ! -f $T ]; then
  ready; echo "== $(date) self-tests 1-2"
  $PYQ pilot/fresh_u.py --input time --dataset ManySig --tol_pkts 3 --code $IB --round 0 --seed 2023 --qwen $QW \
      --p $R/runs/exp38/ManySig/weights/qwen_Qwen3.5-0.8B_pretrained_saug_r0_s2023.pt --expect_json $P38.json \
      --same_as $R/runs/exp38/fresh/fresh_paug_ManySig_s2023_r0.npz --check_det "$(bfile ManySig 2023 0)" --out $T \
      || echo "== FAIL self-tests"
fi
[ -f $T ] || { echo "== SELFTEST_FAIL: stop"; exit 1; }
echo "== $(date) SELFTEST_OK"
# ---------------------------------------------------------------- fresh outputs of one run (both states)
fresh_pair() {   # fresh_pair DATASET SEED ROUND WORKDIR OUTPREFIX
  local ds=$1 s=$2 r=$3 W=$4 pre=$5 tag=qwen_Qwen3.5-0.8B_pretrained_freq_r${3}_s$2 sel wt key f
  for sel in lossbest accbest; do
    if [ $sel = lossbest ]; then wt=$W/weights/$tag.pt; key=res; else wt=$W/weights/${tag}_accbest.pt; key=res_accbest; fi
    f=${pre}_${sel}_${ds}_s${s}_r$r.npz
    [ -f $f ] && { echo "== skip $ds s$s r$r fresh $sel (done)"; continue; }
    [ -f $wt ] || { echo "== no $ds s$s r$r $sel weights: skip fresh"; continue; }
    ready; echo "== $(date) $ds U s$s r$r fresh $sel"
    $PYQ pilot/fresh_u.py --input freq --dataset $ds --tol_pkts 3 --code $IB --round $r --seed $s --qwen $QW \
        --p $wt --expect_json $W/$tag.json --expect_key $key --check_det "$(bfile $ds $s $r)" --out $f \
        || echo "== FAIL $ds s$s r$r fresh $sel"
  done
}
# ---------------------------------------------------------------- 1. smoke (ManySig, freq path)
SM=$E/smoke/qwen_Qwen3.5-0.8B_pretrained_freq_r0_s2023.json
if [ ! -f $SM ]; then
  ready; echo "== $(date) ManySig U smoke"
  $PYQ pilot/qwen_run_v6.py --dataset ManySig --input freq --accbest 1 --no_probes --code $IB --qwen $QW \
      --workdir $E/smoke --init pretrained --round 0 --seed 2023 --max_steps 20 || echo "== FAIL smoke"
fi
[ -f $SM ] || { echo "== SMOKE_FAIL: stop"; exit 1; }
fresh_pair ManySig 2023 0 $E/smoke $E/smoke/fresh_u
for sel in lossbest accbest; do
  [ -f $E/smoke/fresh_u_${sel}_ManySig_s2023_r0.npz ] || { echo "== SMOKE_FRESH_FAIL ($sel): stop"; exit 1; }
done
echo "== $(date) SMOKE_OK"
# ---------------------------------------------------------------- 2-3. training + per-window outputs
run_block() {   # run_block DATASET SEED
  local ds=$1 s=$2 W=$E/$1 r tag
  mkdir -p $W
  for r in 0 1 2 3; do
    tag=qwen_Qwen3.5-0.8B_pretrained_freq_r${r}_s$s
    if [ -f $W/$tag.json ]; then echo "== skip $ds s$s r$r train (done)"; else
      ready; echo "== $(date) $ds U s$s r$r train"
      $PYQ pilot/qwen_run_v6.py --dataset $ds --input freq --accbest 1 --no_probes --code $IB --qwen $QW \
          --workdir $W --init pretrained --round $r --seed $s || echo "== FAIL $ds s$s r$r train"
    fi
    fresh_pair $ds $s $r $W $E/fresh/fresh_u
  done
  echo "== $(date) BLOCK_${ds}_s${s}_DONE"
}
for s in 2023 2024 2025; do run_block ManyRx $s; done
for s in 2023 2024 2025; do run_block ManySig $s; done
echo "== $(date) EXP39_DONE"
