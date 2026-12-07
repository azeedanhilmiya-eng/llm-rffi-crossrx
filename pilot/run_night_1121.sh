#!/bin/bash
# 2026-11-21 ~21:00 (user: "现在就写，把任务队列排大约12个小时"; design "P 是唯一的老师"). Replaces run_kdP_chain.sh,
# which was stopped while it was still waiting (it had not started anything). About 12 h, in this order:
#  0. wait for the ManySig Qwen chain (run_manysig_qwen.sh, experiment 13)
#  1. experiment 13, pre-registered "read twice" check on ManySig: qwen_lm_v11.py --stage fresh --dataset ManySig with
#     the ManySig B checkpoints, folds 0-3 (inference only; rule fixed in 千问实验记录.md before any ManySig result)
#  2. experiment 14, distillation from P only: smoke, then folds 3 and 1 (most flagged windows)
#  3. experiment 15, route = dual reading inside ONE model, post-trained from the P-only distilled model of the same
#     fold with P as the only teacher (frequency and time prompts) and P's projector as the time path: smoke on fold 3,
#     then R fold 3, R fold 1, and the control C fold 1 (the same post-training without the time path)
# A failing step is logged and the queue goes on; the route runs need the route smoke and their fold's P-only model.
#   usage (in R/pilot): pkill -f run_kdP_chain.sh; nohup bash run_night_1121.sh >> ../logs/night_1121.log 2>&1 &
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
export PYTHONPATH=$R/baselines/_shims PYTHONUTF8=1 HF_HOME=$R/cache/hf
echo "== $(date) start"; md5sum pilot/qwen_lm_v11.py pilot/fresh_data2.py pilot/resync_eval.py pilot/run_night_1121.sh
while pgrep -f run_manysig_qwen.sh > /dev/null; do echo "== $(date) waiting for the ManySig Qwen chain"; sleep 300; done
ready() {
  avail=$(df --output=avail -BG "$R" | tail -1 | tr -dc 0-9)
  [ "$avail" -ge 20 ] || { echo "== only ${avail} GB free on the project disk (need 20): stop"; exit 1; }
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 9000 ] && break
    echo "== $(date) GPU busy (${used} MiB used), waiting 5 min"; sleep 300
  done
}
PY=env/qwen/bin/python
P11="$PY pilot/qwen_lm_v11.py --code $R/baselines/train/IB-RFF --qwen $R/models/Qwen3.5-0.8B --seed 2023"
TCH=$R/runs/qwen_lm_v8/teachers; QPW=$R/runs/qwen_pilot/weights
MS=$R/runs/qwen_lm_v10_manysig; MSF=$R/runs/qwen_lm_v11_manysig_fresh; KP=$R/runs/qwen_lm_v11_kdP; RT=$R/runs/qwen_lm_v11_route
mkdir -p $MSF
# ---- 1. ManySig read-twice check (inference only)
for r in 0 1 2 3; do
  [ -f $MSF/fresh_B_r$r.npz ] && { echo "== skip ManySig fresh r$r (done)"; continue; }
  [ -f $MS/weights/lm_freq_sft_selacc_r${r}_s2023.pt ] || { echo "== no ManySig B r$r weights: skip"; continue; }
  ready; echo "== $(date) ManySig fresh r$r"
  $P11 --dataset ManySig --input freq --stage fresh --workdir $MSF --round $r \
      --init_from $MS/weights/lm_freq_sft_selacc_r${r}_s2023.pt --expect_json $MS/lm_freq_sft_selacc_r${r}_s2023.json \
      --fresh_out $MSF/fresh_B_r$r.npz || echo "== FAIL ManySig fresh r$r"
done
# ---- 2. distillation from P only
KPC="--input freq --select acc --tag_extra selacc_kdP"
ready; echo "== $(date) kdP smoke"
if $P11 $KPC --kd $TCH/teach_P_r0.npz --workdir ${KP}_smoke --round 0 --eval_max 256 --base_n 256 --max_steps 6 --warmup 2; then
  echo "== $(date) kdP SMOKE_OK"
  for r in 3 1; do
    ready; echo "== $(date) kdP r$r"
    $P11 $KPC --kd $TCH/teach_P_r$r.npz --workdir $KP --round $r || echo "== FAIL kdP r$r"
  done
else
  echo "== kdP SMOKE_FAIL"
fi
# ---- 3. dual reading inside one model (route), P as the only teacher
RC="--input freq --stage route --lr 2e-5 --lr_new 2e-4 --route_db 10 --route_q 0.25 --lp_epochs 3 --route_epochs 8 --route_warmup 100"
route() {   # $1 = fold, $2 = R (with the time path) or C (control)
  r=$1; init=$KP/weights/lm_freq_sft_selacc_kdP_r${r}_s2023.pt; js=$KP/lm_freq_sft_selacc_kdP_r${r}_s2023.json
  [ -f $init ] || { echo "== no P-only distilled model for r$r: skip route $2 r$r"; return; }
  if [ $2 = R ]; then
    x="--route_time 1 --kd_time $TCH/teach_P_r$r.npz --time_proj_from $QPW/qwen_Qwen3.5-0.8B_pretrained_r${r}_s2023.pt --save_weights 1"
  else
    x="--route_time 0 --save_weights 0"
  fi
  ready; echo "== $(date) route $2 r$r"
  $P11 $RC --kd $TCH/teach_P_r$r.npz --init_from $init --expect_json $js --tag_extra $2 --workdir $RT --round $r $x \
      || echo "== FAIL route $2 r$r"
}
if [ -f $KP/weights/lm_freq_sft_selacc_kdP_r3_s2023.pt ]; then
  ready; echo "== $(date) route smoke"
  if $P11 $RC --kd $TCH/teach_P_r3.npz --init_from $KP/weights/lm_freq_sft_selacc_kdP_r3_s2023.pt --route_time 1 \
       --kd_time $TCH/teach_P_r3.npz --time_proj_from $QPW/qwen_Qwen3.5-0.8B_pretrained_r3_s2023.pt --tag_extra R \
       --workdir ${RT}_smoke --round 3 --eval_max 256 --max_steps 6 --save_weights 0; then
    echo "== $(date) route SMOKE_OK"
    route 3 R; route 1 R; route 1 C
  else
    echo "== route SMOKE_FAIL"
  fi
else
  echo "== no P-only distilled model for fold 3: route skipped"
fi
echo "== $(date) NIGHT_DONE"
