#!/bin/bash
# 2026-11-22 (user: "你安排上之后的实验，做完公平对照后去按照这个方法跑ManySig，如果还有时间就跑一些其他的，对了，还有多种子
# 实验"). Main GPU queue, about 20 h; rules pre-registered in 千问实验记录.md (experiments 17-19) before the start.
#   A. experiment 17, fair comparison (inference only): bl_fsr.py on FAN (seeds 2023 / 2024 / 2025), IB-RFF, WaveMLP,
#      ASKNet (seed 2023), ManyRx, 4 folds -> fair_report.py: the same frame-structure reading (read twice + x P) on
#      every model.
#   B. experiment 18, FSR on ManySig: bl_fsr.py on the four ManySig baselines; B's ManySig checkpoints through
#      qwen_lm_v12.py --stage fresh (packet tolerance 3); P trained on ManySig (qwen_run_v2.py --dataset ManySig, the
#      recipe of the ManyRx P), fresh_ext2.py -> fair_report.py.
#   C. experiment 19, seeds (ManyRx): B seed 2024 folds 2-3 (qwen_lm_v8.py, the command of the seed-2024 folds 0-1),
#      fresh stage of all four seed-2024 folds; P seed 2024 (qwen_run.py) + fresh_ext2.py; report seed 2024; then the
#      same for seed 2025 (B folds 0-3, then P). The baselines' own seeds 2024 / 2025 train in run_fair_blseeds.sh.
# Every step skips when its output exists (re-running resumes); a failed step is logged and the queue goes on, steps
# that need its output skip. Nothing existing is overwritten (all scripts refuse to).
#   usage (in R/pilot): nohup bash run_fair_main.sh >> ../logs/fair_main.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) start"
md5sum pilot/bl_fsr.py pilot/fair_report.py pilot/seeds_report.py pilot/qwen_lm_v12.py pilot/qwen_lm_v8.py \
       pilot/qwen_run.py pilot/qwen_run_v2.py pilot/fresh_ext2.py pilot/fresh_data2.py pilot/resync_eval.py \
       pilot/run_fair_main.sh
df -h "$R" | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
PYB=$R/env/rffi/bin/python; PYQ=$R/env/qwen/bin/python
B=$R/baselines; IB=$B/train/IB-RFF; WM=$B/train/WaveMLP-RFF; AK=$B/train/ASKNet-RFF/WiSig
QW=$R/models/Qwen3.5-0.8B
O=$R/runs/fair; RP=$O/reports; mkdir -p $O/manyrx $O/manysig $O/b_s2024 $O/b_s2025 $O/p_s2024 $O/p_s2025 $RP
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 15 ] || { echo "== only ${avail} GB free on the project disk (need 15): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
blf() {   # blf OUT MODEL CODE DATASET ROUND W_CR W_CRD LOG_CR LOG_CRD [extra]
  local out=$1; shift
  [ -f "$out" ] && { echo "== skip $(basename $out) (done)"; return 0; }
  ready; echo "== $(date) bl_fsr $(basename $out)"
  $PYB pilot/bl_fsr.py --out "$out" --model "$1" --code "$2" --ib_code $IB --dataset "$3" --round "$4" \
      --w_cr "$5" --w_crd "$6" --log_cr "$7" --log_crd "$8" "${@:9}" || echo "== FAIL bl_fsr $(basename $out)"
}
have4() { for r in 0 1 2 3; do [ -f "$(echo "$1" | sed "s/{r}/$r/")" ] || return 1; done; return 0; }
report() {   # report OUTNAME LABEL BPAT PPAT [name=pattern ...]   (only baselines with all four folds)
  local name=$1 label=$2 bp=$3 pp=$4; shift 4
  have4 "$bp" && have4 "$pp" || { echo "== report $name: B or P files missing, skipped"; return 0; }
  local args=()
  for kv in "$@"; do have4 "${kv#*=}" && args+=(--bl "$kv") || echo "== report $name: ${kv%%=*} incomplete, left out"; done
  $PYB pilot/fair_report.py --b "$bp" --p "$pp" "${args[@]}" --label "$label" --out $RP/$name.json > $RP/$name.txt 2>&1 \
      && cat $RP/$name.txt || { echo "== FAIL report $name"; tail -5 $RP/$name.txt; }
}

# ======================================================================== A. experiment 17 (ManyRx, inference only)
ACR=(0.08 0.008 0.004 0.01); ACRD=(0.01 0.008 0.08 0.004)
for r in 0 1 2 3; do
  for s in 2023 2024 2025; do
    w="$B/runs_align_ne/none/weights/FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round=${r}_seed=${s}.pth"
    blf $O/manyrx/fan_s${s}_r$r.npz fan $IB ManyRx $r "$w" "$w" \
        $R/runs/align_ne/train/none_s${s}_r${r}_FAN_CR.log $R/runs/align_ne/train/none_s${s}_r${r}_FAN_CRD.log
  done
  wi="$B/runs_ibrff/none/weights/FAN_DSCNN_16_128_2.0_"
  blf $O/manyrx/ibrff_s2023_r$r.npz ibrff $IB ManyRx $r "${wi}${ACR[$r]}_1_ManyRx_[1, 2]_test_round=${r}_seed=2023.pth" \
      "${wi}${ACRD[$r]}_1_ManyRx_[1, 2]_test_round=${r}_seed=2023.pth" \
      $R/runs/bl/train/IB_r${r}_CR_a${ACR[$r]}.log $R/runs/bl/train/IB_r${r}_CRD_a${ACRD[$r]}.log
  ww=$B/runs_wavemlp/weights/ManyRx; t="noeq_tx10_wave1_lvl5_learn1_randn_k32_wlrm1.0_date1_2_round${r}_seed2023.pth"
  blf $O/manyrx/wavemlp_s2023_r$r.npz wavemlp $WM ManyRx $r ${ww}_CR_$t ${ww}_CRD_$t \
      $R/runs/bl/train/WM_r${r}_CR.log $R/runs/bl/train/WM_r${r}_CRD.log --wm_levels 5 --wm_kernel 32
  wa=$B/runs_asknet/weights/ManyRx; t="date1_2_round${r}_seed2023_ps64_d128_mlp2.0.pth"
  blf $O/manyrx/asknet_s2023_r$r.npz asknet $AK ManyRx $r ${wa}_CR_$t ${wa}_CRD_$t \
      $R/runs/bl/train/AK_r${r}_CR.log $R/runs/bl/train/AK_r${r}_CRD.log
done
report manyrx_s2023 "exp 17 ManyRx seed 2023" "$R/runs/qwen_lm_v11_fsrB/fresh_B_r{r}.npz" \
    "$R/runs/qwen_lm_v9/fresh/fresh_p_r{r}.npz" fan="$O/manyrx/fan_s2023_r{r}.npz" \
    ibrff="$O/manyrx/ibrff_s2023_r{r}.npz" wavemlp="$O/manyrx/wavemlp_s2023_r{r}.npz" \
    asknet="$O/manyrx/asknet_s2023_r{r}.npz"
echo "== $(date) EXP17_DONE"

# ======================================================================== B. experiment 18 (ManySig)
M=$R/runs/manysig; MS=$R/runs/qwen_lm_v10_manysig; QPM=$R/runs/qwen_pilot_manysig; mkdir -p $QPM
MCR=(0.1 0.004 0.08 0.1); MCRD=(0.04 0.001 0.08 0.1)
for r in 0 1 2 3; do
  w="$M/fan/weights/FAN_DSCNN_32_128_2.0_0.0_0_ManySig_[1, 2]_test_round=${r}_seed=2023.pth"
  blf $O/manysig/fan_s2023_r$r.npz fan $IB ManySig $r "$w" "$w" $M/logs/fan_r${r}_CR.log $M/logs/fan_r${r}_CRD.log
  wi="$M/ibrff/weights/FAN_DSCNN_32_128_2.0_"
  blf $O/manysig/ibrff_s2023_r$r.npz ibrff $IB ManySig $r "${wi}${MCR[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=2023.pth" \
      "${wi}${MCRD[$r]}_1_ManySig_[1, 2]_test_round=${r}_seed=2023.pth" $M/logs/ib_r${r}_CR.log $M/logs/ib_r${r}_CRD.log
  ww=$M/wavemlp/weights/ManySig; t="noeq_tx6_wave1_lvl4_learn1_randn_k16_wlrm1.0_date1_2_round${r}_seed2023.pth"
  blf $O/manysig/wavemlp_s2023_r$r.npz wavemlp $WM ManySig $r ${ww}_CR_$t ${ww}_CRD_$t \
      $M/logs/WM_r${r}_CR.log $M/logs/WM_r${r}_CRD.log --wm_levels 4 --wm_kernel 16
  wa=$M/asknet/weights/ManySig; t="date1_2_round${r}_seed2023_ps64_d128_mlp2.0.pth"
  blf $O/manysig/asknet_s2023_r$r.npz asknet $AK ManySig $r ${wa}_CR_$t ${wa}_CRD_$t $M/logs/AK_r${r}_CR.log $M/logs/AK_r${r}_CRD.log
done
for r in 0 1 2 3; do   # B on ManySig: per-packet outputs of the experiment-13 checkpoints (v12 = v11 + packet tolerance)
  f=$O/manysig/fresh_B_r$r.npz
  [ -f $f ] && { echo "== skip ManySig B fresh r$r (done)"; continue; }
  ready; echo "== $(date) ManySig B fresh r$r"
  $PYQ pilot/qwen_lm_v12.py --code $IB --qwen $QW --seed 2023 --dataset ManySig --input freq --stage fresh \
      --workdir $O/manysig --round $r --init_from $MS/weights/lm_freq_sft_selacc_r${r}_s2023.pt \
      --expect_json $MS/lm_freq_sft_selacc_r${r}_s2023.json --expect_tol_pkts 3 --fresh_out $f \
      || echo "== FAIL ManySig B fresh r$r"
done
for r in 0 1 2 3; do   # P on ManySig: the ManyRx P recipe (qwen_run.py defaults), --dataset ManySig
  if [ -f $QPM/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.json ]; then echo "== skip ManySig P train r$r (done)"; else
    ready; echo "== $(date) ManySig P train r$r"
    $PYQ pilot/qwen_run_v2.py --dataset ManySig --code $IB --qwen $QW --workdir $QPM --init pretrained --round $r \
        --seed 2023 || echo "== FAIL ManySig P train r$r"
  fi
  f=$O/manysig/fresh_p_r$r.npz
  [ -f $f ] && { echo "== skip ManySig P fresh r$r (done)"; continue; }
  [ -f $QPM/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt ] || { echo "== no ManySig P r$r weights: skip"; continue; }
  ready; echo "== $(date) ManySig P fresh r$r"
  $PYQ pilot/fresh_ext2.py --dataset ManySig --tol_pkts 3 --code $IB --round $r --seed 2023 --qwen $QW \
      --p $QPM/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt \
      --expect_json $QPM/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.json --out $f || echo "== FAIL ManySig P fresh r$r"
done
report manysig_s2023 "exp 18 ManySig seed 2023" "$O/manysig/fresh_B_r{r}.npz" "$O/manysig/fresh_p_r{r}.npz" \
    fan="$O/manysig/fan_s2023_r{r}.npz" ibrff="$O/manysig/ibrff_s2023_r{r}.npz" \
    wavemlp="$O/manysig/wavemlp_s2023_r{r}.npz" asknet="$O/manysig/asknet_s2023_r{r}.npz"
echo "== $(date) EXP18_DONE"

# ======================================================================== C. experiment 19 (seeds, ManyRx)
V8=$R/runs/qwen_lm_v8; QP=$R/runs/qwen_pilot
seed_block() {   # seed_block SEED "B folds to train"
  local s=$1
  for r in $2; do
    if [ -f $V8/lm_freq_sft_selacc_r${r}_s$s.json ]; then echo "== skip B s$s r$r (done)"; else
      ready; echo "== $(date) B train s$s r$r"
      $PYQ pilot/qwen_lm_v8.py --code $IB --qwen $QW --seed $s --input freq --select acc --tag_extra selacc \
          --workdir $V8 --round $r || echo "== FAIL B train s$s r$r"
    fi
  done
  for r in 0 1 2 3; do
    f=$O/b_s$s/fresh_B_r$r.npz
    [ -f $f ] && { echo "== skip B fresh s$s r$r (done)"; continue; }
    [ -f $V8/weights/lm_freq_sft_selacc_r${r}_s$s.pt ] || { echo "== no B s$s r$r weights: skip"; continue; }
    ready; echo "== $(date) B fresh s$s r$r"
    $PYQ pilot/qwen_lm_v12.py --code $IB --qwen $QW --seed $s --input freq --stage fresh --workdir $O/b_s$s --round $r \
        --init_from $V8/weights/lm_freq_sft_selacc_r${r}_s$s.pt --expect_json $V8/lm_freq_sft_selacc_r${r}_s$s.json \
        --expect_tol_pkts 3 --fresh_out $f || echo "== FAIL B fresh s$s r$r"
  done
  for r in 0 1 2 3; do
    if [ -f $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.json ]; then echo "== skip P s$s r$r (done)"; else
      ready; echo "== $(date) P train s$s r$r"
      $PYQ pilot/qwen_run.py --code $IB --qwen $QW --workdir $QP --init pretrained --round $r --seed $s \
          || echo "== FAIL P train s$s r$r"
    fi
    f=$O/p_s$s/fresh_p_r$r.npz
    [ -f $f ] && { echo "== skip P fresh s$s r$r (done)"; continue; }
    [ -f $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.pt ] || { echo "== no P s$s r$r weights: skip"; continue; }
    ready; echo "== $(date) P fresh s$s r$r"
    $PYQ pilot/fresh_ext2.py --tol_pkts 3 --code $IB --round $r --seed $s --qwen $QW \
        --p $QP/weights/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.pt \
        --expect_json $QP/qwen_Qwen3.5-0.8B_pretrained_r${r}_s$s.json --out $f || echo "== FAIL P fresh s$s r$r"
  done
  report manyrx_s$s "exp 19 ManyRx seed $s" "$O/b_s$s/fresh_B_r{r}.npz" "$O/p_s$s/fresh_p_r{r}.npz" \
      fan="$O/manyrx/fan_s${s}_r{r}.npz" ibrff="$O/manyrx/ibrff_s${s}_r{r}.npz" \
      wavemlp="$O/manyrx/wavemlp_s${s}_r{r}.npz" asknet="$O/manyrx/asknet_s${s}_r{r}.npz"
}
seed_block 2024 "2 3"
echo "== $(date) SEED2024_DONE"
seed_block 2025 "0 1 2 3"
echo "== $(date) SEED2025_DONE"
$PYB pilot/seeds_report.py $RP manyrx_s2023 manyrx_s2024 manyrx_s2025 > $RP/seeds.txt 2>&1 && cat $RP/seeds.txt \
    || echo "== FAIL seeds report"
ls -la $O/* | tail -80
echo "== $(date) FAIR_MAIN_DONE"
