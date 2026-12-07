"""v20 (2026-11-26, user "格物致知！"; experiment 37 B): v19 plus --stage attr (inference + input gradients, no
  training): with --init_from (checked on the full CR set against --expect_json), for every packet of transmitter
  --attr_tx in CR (days 1-2) and CRD (days 3-4) of the fold: m = logit(tx) - max over the other classes (digit
  logits of the LM head), attribution = d m / d input x input, summed over the real / imaginary channel -> one value
  per frequency bin (256). Model parameters frozen (requires_grad False). Output --attr_out (.npz): per set the packet
  indices into the set (same order as --stage fresh), unit, prediction, competitor, margin and attribution.
  Defaults are v19 exactly.
v19 (2026-11-26, user "登记并跑"; experiment 35 E1-E4): v18 plus --spec_set e35 for --stage spec: conditions none,
  cshift_1/2/4/8/16 (circular shift in time = pure linear phase ramp; sign +/- at random), zshift_4/8/16 (shift with
  zeros, power re-normalised, as tshift but fixed |s|), smoothgain / roughgain (complex gain per bin: magnitude in dB
  and phase drawn as a random field over the 256 bins, standardised to std 1.5 dB and 1.0 rad; smooth = first 4 DCT
  basis functions, rough = independent per bin; same per-bin spread), smoothphase (smooth phase field, std pi, |Z|
  kept), randphase (as v18). Sets: --spec_sets (default seen_same,CR for e35). Defaults (--spec_set v18) are v18 exactly.
v18 (2026-11-25, user "登记并跑"; experiment 34): v17 plus --stage spec (inference only, --init_from): which part of
  the input spectrum the frequency-domain model uses. First the plain CR accuracy is checked against --expect_json.
  Then on a fixed draw of --spec_n packets of seen_same, CR and CRD (the same draw as evaluate()'s subsets) the digit
  probabilities are recorded for 8 input conditions: none; randphase (|Z| kept, phase uniform random per bin);
  mag (|Z|, phase 0); phaseonly (phase kept, constant magnitude with the packet's power); tshift (time-domain shift
  as the training augmentation, |s| in [--shift_min, --shift_max], sign +/- 1/2, zeros, power re-normalised, every
  packet); inband (|k| <= 84 of the 256 fftshifted bins kept, the rest zeroed); outband (|k| > 84 kept); low32
  (|k| <= 32 kept). Random draws: np.random.RandomState(1000 + 100 * set + condition), the same for every model.
  Output --spec_out (.npz). Defaults are v17 exactly.
v17 (2026-11-24, user "登记并做"; experiment 30): v16 plus --stage mech (inference only): for the test set CR of
  the fold, with --init_from: CR accuracy (checked against --expect_json when given), the hidden state at the answer
  position -> PCA 64 (receiver probe), attention lag profiles of the full-attention layers over the 31 signal tokens
  on 400 good / 400 bad windows, hidden-state lag similarity of every layer, and accuracy when 40 time samples are
  zeroed at offsets 0..200 (1000 good windows; occlusion before the spectrum). Output --mech_out (.npz).
  Defaults are v16 exactly.
v16 (2026-11-24, user "加，排到前面"; experiment 29): v15 plus the training-time random-shift augmentation of
  experiment 28 (aug_run.py) for model B. --shift_aug p: every TRAINING packet of every batch, with probability p,
  is shifted by s samples in the TIME domain (|s| uniform in [--shift_min, --shift_max] = 3..20, sign +/- 1/2):
  s > 0 -> s zeros in front, last s samples dropped; s < 0 -> first |s| samples dropped, |s| zeros at the end; then
  power-normalised as the authors' preprocessing and only then turned into the model input (spectrum for --input
  freq). RNG np.random.RandomState(seed + 7), as aug_run.py. Validation, test and selection are unchanged.
  TAG gets "_saug" (before --tag_extra). Defaults (--shift_aug 0) are v15 exactly.
v15 (2026-11-24, user "加上": the no-prompt ablation suggested by the SCIS LLM4BF paper): v14 plus
  --prompt none : the natural-language text of the user turn is removed; the user turn holds ONLY the signal tokens
                  (chat-template tokens, the assistant turn and the digit answer are unchanged). Defaults (--prompt
                  full) are v14 exactly. TAG gets "_noprompt" (before --tag_extra).
v14 (2026-11-24, 师兄's gaps 1 and 1'; user "按清单来"): v12 plus two switches for matched controls of model B.
  --init random : the SAME architecture (Qwen3.5 config, language-model head, tied embeddings) built from the config
                  with the library's own random initialisation instead of the pretrained weights (as qwen_run.py
                  --init random). Everything else (input, prompt, loss, optimiser, selection) is unchanged.
  --head cls    : the language-model head is NOT used for the answer: a new linear layer (H -> TX, no bias, normal
                  std 0.02 = the usual sequence-classification head of decoder LLMs) reads the hidden state of the
                  last prompt token (the position whose LM logits give the digit in the default run); loss = plain
                  cross-entropy over the TX classes (no <|im_end|> term). Internally the class logits are written
                  into the digit columns of a vocabulary-sized tensor filled with -1e4, so every v12 path (training
                  accuracy, evaluate(), --stage fresh) works unchanged; CE over that tensor equals CE over the classes.
  TAG gets "_rand" / "_cls" (before --tag_extra), so these runs never overwrite the default ones.
  Defaults (--init pretrained --head lm) are v12 exactly.
Qwen3.5 with its language-model head KEPT: the device identity is generated as text (one digit 0-9), trained by
SFT and then GRPO (2026-11-16; 师兄: "保留结构，然后上 GRPO"; first round without any noise, user 11-16).
v2 (2026-11-17, after an independent review): random fixed eval subsets (base/eval_max), GRPO epoch-0 start from
the SFT model, fp32 reference model (KL exactly 0 at start), SFT numbers reported on the bf16-rounded weights that
GRPO starts from, non-finite loss keeps the best state, results written before the weights.
v3 (2026-11-17, user "换4b试试"; Qwen3.5-4B cannot be fully fine-tuned in 24 GB): --lora r. Everything else is v2.
  The whole Qwen model (decoder, token embeddings, lm_head) is loaded in bf16 and FROZEN; rank-r LoRA (alpha 2r,
  B = 0 at start, fp32 parameters) on every Linear inside the decoder layers, the same LoRALinear as qwen_run.py's
  4B classification-head run; the signal projector (Conv1d patches + gain) is trained in fp32 as in v2.
  Defaults with LoRA: lr 2e-4 (sft, as qwen_run.py's 4B run) / 3e-5 (grpo; LoRA usually needs ~10x the full
  fine-tuning lr, v2 used 3e-6).
  GRPO reference = the SFT model without a second copy of the 4B weights: every LoRA layer keeps a frozen copy of
  its SFT adapters (A_ref, B_ref) and the projector is copied; the reference forward switches to those copies (and
  to eval mode, as v2's separate reference model) and switches back before the policy's backward pass.
  Checkpoints with LoRA hold only the trainable tensors (fp32: LoRA + projector), so no bf16 rounding step is
  needed: the reported SFT numbers and the GRPO starting point are the same weights.
  TAG with LoRA: lm_<input>_<stage>_<model dir name>_lora<r>_r<round>_s<seed> (no clash with the 0.8B files).
v4 (2026-11-17, 师兄: "当前的 GRPO 的 reward 太简单，对于样本的真实奖励不足 ... 先用 0.8 继续把方法找好"):
  Facts behind the change: the SFT model already gets 95-99 % of its own training packets right, so GRPO on those
  packets had only 1-6 % active groups (8 samples with mixed rewards), and its reward never measured what the task
  needs (a receiver / day the model has not been trained on). Simulated receiver impairments are NOT used as the
  reward: LO offset, DC, IQ imbalance and spectral tilt were already ruled out as the main cause of the
  cross-receiver errors (RESULTS.md). v4 instead lets the reward come from REAL held-out receivers / days of the
  training split (still zero target data: the 8 test receivers and days 3-4 are never touched before testing):
  --units {all, rxA, rxB, day1, day2} selects the training packets AND the model-selection (validation) packets
    of this stage; final evaluation is unchanged (seen_same = the full validation split of all 24 training
    receivers, seen_d34, CR, CRD). rxB = 1/4 of the training receivers of each hardware model (rounded; 1 if the
    model has 2-3 training receivers, 0 if it has only 1, so rxA keeps every model; np.random.RandomState(seed +
    100 * round)); fold 0 -> rxB = [12, 14 (B210), 16, 19 (N210), 24, 27 (X310)]; rxA = the other 18; day1 / day2 = all 24 training
    receivers, that day only. Planned pairs: SFT on rxA -> GRPO on rxB (reward on receivers the SFT never saw)
    vs GRPO on rxA (same SFT, reward on its own data); SFT on day1 -> GRPO on day2 vs GRPO on day1.
  --stage sftc: control for "GRPO = just more training": continue SFT from --init_from with exactly GRPO's rule
    (constant lr, default 3e-6 / 3e-5 with LoRA; epoch 0 = the start model; best = highest greedy validation accuracy;
    patience 3; cap 8 epochs), only the loss differs (cross-entropy instead of the GRPO objective).
v5 (2026-11-18, user "先修 SFT"): offline check of the v2/v3 histories showed that SFT chosen by the LOWEST
  validation loss stops at epoch 5-8 while the validation ACCURACY keeps rising after the lr drop (+0.4 to +1.8
  in all 6 runs), and GRPO's best validation accuracy did not exceed the later SFT epochs in 5 of 6 runs.
  --select acc (sft only): best state = highest greedy validation accuracy ("free", the same rule as grpo /
    sftc), early stopping after --patience epochs without a better accuracy. Everything else is unchanged, in
    particular ReduceLROnPlateau still steps on the validation LOSS, so the training trajectory is the v4 one and
    only the stopping / selection rule differs. The loss-best state of the same run is evaluated as well
    (json "res_lossbest", probs_TAG_lossbest.npz): a paired comparison of the two rules inside one training run.
  --tag_extra X appends _X to the TAG (keeps v5 files apart from the v2/v4 ones); an existing TAG.json is never
    overwritten (the run stops) unless --max_steps (smoke).
v6 (2026-11-19, user "顺序1和2都跑吧"; offline diagnosis 2 in 千问实验记录.md):
  --input tf : time AND frequency views of the same packet in one prompt ("data organisation" D): two <SIGNAL>
    slots, the first filled by the time projector (as --input time), the second by a SEPARATE frequency projector
    (patch_f / gain_f, same geometry, on the --input freq transform). Fact behind it: on fold 0 the time and freq
    models are complementary (CR: at least one right 96.4 %, freq alone 93.2 %), but adding their probabilities
    hurts CRD (the time model is weak across days), so the model should learn to weigh the views itself.
  --stage eval (no training): weight-space ensembling of finished checkpoints, evaluated on all four sets.
    --wise "0.5,...,1.0" with --init_from FT.pt: WiSE-FT style interpolation of the LANGUAGE MODEL weights between
      the pretrained Qwen (as loaded from --qwen) and the fine-tuned checkpoint, theta = (1-a) base + a ft, for every
      "lm.*" tensor; the signal projector (no pretrained version exists) always comes from the checkpoint. a = 1.0
      must reproduce the checkpoint's own numbers (check by hand against its v5 json; no assertion here). "selected_wise" = the a with the best seen_same
      (= the 30 % validation split of the training receivers) accuracy, ties -> larger a; zero target data.
    --soup "A.pt,B.pt[,...]" (repeatable): uniform average of all tensors of fine-tuned checkpoints that start from
      the same pretrained model and the same projector initialisation (same seed).
v7 (2026-11-20, user "试第 0、3 折"; offline diagnosis 3 in 千问实验记录.md): --hb_aug P, "missing-band" augmentation
  for --input freq, SFT only. Fact behind it: 7 of the 32 receivers (3 X310, 4 N210) receive NOTHING in about
  -8.3..-3 MHz (that band sits at the noise floor, ~20 dB under the upper half, on all four days), and on those
  receivers the Qwen gap between "seen in training" and "not seen" is 5.6 points vs 3.0 on the others; a CPU
  LDA proxy with this augmentation gained +3.9 / +4.1 (CR / CRD) on them, others unchanged.
  Zero target data: which training receivers are deficient and which bins they miss is detected from the TRAINING
  split of the 24 training receivers only (hb_detect: per receiver, mean log power per bin vs the per-bin median
  over the training receivers; deficient = at least --hb_min_bins in-band bins (|f| <= 8.3 MHz, 802.11 occupies
  +-8.125 MHz) more than --hb_thr dB below the median; band = in-band bins whose median deficit over the deficient
  receivers exceeds --hb_thr, filled to a contiguous span; on this data -8.2..-2.6/-2.7 MHz). Training only: each packet of a NON-deficient training receiver is, with probability
  P, given that band as complex Gaussian noise at the packet's own noise-floor power (median out-of-band |Z|^2 / ln 2), then rescaled
  to its original total power (real deficient packets are power-normalised after the loss). Separate RNG
  (seed + 7), so the epoch order and initialisation are those of the run without augmentation. Validation
  (seen_same) and all test sets are untouched.
v8 (2026-11-20, user "试集成蒸馏"; offline diagnoses 4-5 in 千问实验记录.md): ensemble distillation into ONE model.
  Fact behind it: averaging the probabilities of models with different inputs / architectures raises CR / CRD by
  about 1 point (freq SFT + time-freq SFT + method-1 time classifier + FAN: 92.29 / 91.24 vs 91.04 / 89.57), but that
  needs 4 models at test time. The remaining single-model errors are confident confusions of a few transmitter pairs.
  --stage dump --init_from CK.pt --dump_out F.npz: no training; the loaded model's ten digit logits (float32) on the
    training packets (D_tr, in order) and on the validation packets (seen_same), plus the labels and a checksum of the
    raw training IQ, so that a student can check it gets exactly the same packets in the same order.
  --kd "A.npz,B.npz,...": SFT with knowledge distillation (Hinton et al. 2015). Teacher target = mean over teachers of
    softmax(logits / --kd_tau); loss = --kd_alpha * (the usual SFT loss) + (1 - --kd_alpha) * tau^2 *
    KL(teacher || softmax(student digit logits / tau)) at the answer position. Defaults tau 4, alpha 0.5, fixed in
    advance (not tuned on any test set). Everything else (selection by validation accuracy on hard labels, the
    learning-rate schedule on the hard validation loss, data, seed) is the v5 "selacc" run. Teachers come from the
    same training packets only (zero target data); dump_ext.py writes the method-1 classifier and FAN teachers.
v9 (2026-11-21, user: "可以用"; pre-check (a) + (b) of the routed dual-read plan in 方案设计_11-21): --stage fresh,
  evaluation only, no training. Loads --init_from (a v8 checkpoint, --input freq), checks that it reproduces its own
  json (--expect_json: seen_same / seen_d34 / CR / CRD accuracy within 0.05), then writes --fresh_out (npz) with, for the
  protocol sets seen_same / seen_d34 / CR / CRD and for the FRESH sets CRf / CRDf (packets 101-200 of every (tx, rx,
  day) cell of the same test receivers, days 1-2 / 3-4; evaluation only, see fresh_data.py):
    <set>_probs  softmax over the ten digits (float32), <set>_y, <set>_unit (rx * 10 + day), <set>_k (packet index
                 inside its cell: 0-99 for seen_d34 / CR / CRD, 100-199 for the fresh sets, -1 for seen_same, a random
                 subset), <set>_snr0 (bad_pkts.py's L-STF periodicity SNR, dB), <set>_cls / <set>_D / <set>_Dest
                 (resync_eval.py's detection: 0 aligned, 1 shifted, 2 no periodic preamble; D = applied shift, only
                 non-zero for cls 1; Dest = estimated shift of every packet, as resync_info.npz's D), <set>_rs_idx /
                 <set>_rs_probs (the same model on the re-synchronised copy of every shifted packet,
                 resync_eval.resync with the authors' preprocessing; T = 203 as measured there).
  fresh_data.py and resync_eval.py are loaded by absolute path from this script's directory (not from --code), their
  md5 sums are stored in the npz's info.
  Nothing else changes; the training stages are v8's.
v10 (2026-11-21, 师兄 via the user: "这个数据有两部分你再把另一部分再测一下" -> the other WiSig subset, ManySig):
  --dataset {ManyRx, ManySig}. ManySig = the authors' second protocol in the same code (IB-RFF main.py: 6 transmitters,
  12 receivers in the order of utils/load_data.rx_indexes_of_manysig, main.split_receivers(12, 4, round) = 4 folds of
  3 test receivers, first 100 packets per cell, train days 1-2, CR / CRD, 30 % validation split by the seed). The
  prompt asks for "(0-<TX-1>)" (identical text for ManyRx). diag_fan_errors' receiver tables (RX, TX, RX_MODEL) are
  replaced by the ManySig ones (models from the ManyRx table by receiver name) so that the per-model breakdown and
  the confusion matrices are right. With --dataset ManyRx (default) nothing changes.
v11 (2026-11-21 21:xx, user: "现在就写" + "P 是唯一的老师"): --stage route = frame-structure-aware DUAL READING inside
  ONE model, post-training from --init_from (the P-only distilled model). The model gets a second input path for
  time-domain tokens (patch_t / gain_t, same geometry as the frequency projector, initialised from P's projector,
  --time_proj_from = the method-1 checkpoint). Prompts: F = the v8 frequency prompt; Tb = time-domain samples of a
  window "whose preamble is not aligned with the window start" (flagged: bad_pkts.py's L-STF periodicity SNR <
  --route_db); Tc = time-domain samples of a window "whose window starts with the preamble" (unflagged; training only,
  a random --route_q share per epoch keeps the time path anchored on clean windows).
  Training (all numbers fixed in advance, no model selection: the LAST epoch is the result):
    1. --lp_epochs epochs: only the time projector is trained (Qwen and the frequency projector frozen), time prompts
       only (all flagged packets + a --route_q share of the unflagged ones), lr --lr_new with 50 steps warm-up;
    2. --route_epochs epochs, all parameters: every training packet once as F (target: --kd teachers), plus every
       flagged packet as Tb and a --route_q share of the unflagged as Tc (target: --kd_time teachers); loss of a step =
       mean over all its prompts (CE on digit + EOS mixed with tau^2 KL as v8, same tau / alpha); Adam, lr --lr for
       Qwen + frequency projector and --lr_new for the time projector, --route_warmup steps warm-up then constant.
    The epoch order of phase 2 comes from np.random (the same in the control), all route-specific draws from
    RandomState(seed + 11). --route_time 0 = the CONTROL: the same phase 2 without any time prompt (and no phase 1).
  Before training, the start model's frequency reading must reproduce --expect_json's seen_same accuracy (0.05).
  Evaluation (last epoch, every set): per packet the frequency reading F, the time reading T (Tb if flagged, Tc if
  not), and F on the re-synchronised copy of every shifted window (resync_eval.py, T = 203); readings: "F",
  "dual" = flagged: F x T (product of probabilities), else F (the method's pre-registered output); "F_rs2" = shifted:
  F x F(re-synchronised), else F; "full" = flagged + shifted: F x F_rs x T, flagged: F x T, shifted: F x F_rs, else F.
  Outputs: TAG.json (accuracy of every reading on every set, overall and on flagged / unflagged packets; history),
  probs_TAG.npz (the "dual" reading for R, "F" for the control, v8 format), views_TAG.npz (F, T, F_rs probabilities
  float32, flags, cls, D, labels, units), weights/TAG.pt (bf16, only with --save_weights 1).
  --stage fresh also works with --dataset ManySig (fresh_data2.py = fresh_data.py + a dataset parameter).
v12 (2026-11-22, experiments 18 / 19): v11 + --expect_tol_pkts N: the --stage fresh reproduction check allows
  max(0.05 points, N packets of the set). ManySig's sets have 3600 packets (one packet = 0.028 points); v11's ManySig
  fold 0 stopped at a 2-packet difference (CR 89.611 vs json 89.667: bf16 batches). Default 0 = v11's rule.
  Nothing else changes.
Zero target data, the authors' ManyRx protocol, exactly as qwen_run.py (same data functions, same folds, same
30 % validation split, same evaluation sets seen_same / seen_d34 / CR / CRD); no noise anywhere in this round.

Prompt (Qwen chat template, thinking disabled), answer = "<digit><|im_end|>":
  user: "<text> <SIGNAL> <text> ... Which transmitter (0-9) sent it? Answer with one digit."
  assistant: "<k>"
Input variants (--input), the "data organisation" being compared:
  time : 256-point IQ (power-normalised by the authors' code) -> Conv1d patches (2 -> H, kernel 16, stride 8 = FAN's
         geometry) = 31 signal tokens -> LayerNorm (no affine) x gain (init = RMS of the token embeddings), placed at
         <SIGNAL> via inputs_embeds.
  freq : the same projector on the centred FFT of the complex preamble (fftshift(fft(z)) / sqrt(256): same power),
         31 tokens over frequency instead of time.
  text : NO projector, NO new parameters: the first --text_n complex samples, round(x * --text_scale) clipped to
         +-99, written as text "i,q i,q ..." inside the prompt (the LLM reads the numbers as ordinary tokens).
  ref  : in-context references: one packet of every transmitter (drawn from the TRAINING split of the training
         receivers, labelled "Transmitter k:") followed by the query packet, all through the time projector
         (11 x 31 signal tokens). Train: fresh random references per query and epoch; evaluation: references fixed
         by np.random.RandomState(12345). Still zero target data.
Stages:
  sft  : full fine-tuning (decoder, embeddings / tied lm_head, projector). Loss = mean cross-entropy over the two
         answer tokens (digit, <|im_end|>). The authors' training rule as in qwen_run.py: Adam (wd 0), batch 128,
         ReduceLROnPlateau(0.1, patience 5, min 1e-6) on validation loss, early stop after --patience epochs without a
         better validation loss, --epochs cap; lr 1e-4 with --warmup linear warm-up, bf16 autocast, clip 1.0.
         Before training: "base" evaluation of the untrained model (pretrained Qwen, untrained projector) on up to
         --base_n samples of seen_same and CR.
  grpo : from --init_from (an sft checkpoint). The answer is ONE token, so a rollout is one sample from the policy's
         next-token distribution at the answer position (full vocabulary, temperature --temp): --group samples per
         prompt, reward 1 if the sampled token is the correct digit else 0 (a non-digit answer also gets 0),
         advantage = (r - group mean) / (group std + 1e-4), loss = -mean(A * log pi(sample)) + --beta * KL(pi || pi_ref)
         at the answer position (exact KL over the vocabulary; pi_ref = the frozen sft model). One gradient step per
         batch (on-policy, so the PPO ratio is 1 and clipping is inactive). Constant lr --lr (default 3e-6), no
         reasoning tokens (answer only). Validation each epoch: greedy accuracy on seen_same; best state = highest
         greedy accuracy; stop after --patience epochs without improvement or at --epochs.
Accuracy is reported two ways: "acc" = argmax restricted to the ten digit tokens (main number, comparable with the
classification head), "free" = argmax over the whole vocabulary equals the correct digit (true generation).
Outputs in WORKDIR, TAG = lm_<input>_<stage>_r<round>_s<seed>: lm_TAG.json (args, prompt, history, base, eval),
probs_lm_TAG.npz (softmax over the ten digits, float16), weights/lm_TAG.pt (best state, written once at the end).
usage: python qwen_lm_v8.py --code IBRFF_DIR --qwen MODEL_DIR --workdir DIR --input {time,freq,text,ref}
                         [--stage sft|grpo|sftc --init_from W.pt] [--units all|rxA|rxB|day1|day2] [--round 0] [--lora 16] [--max_steps N --eval_max M (smoke)]
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--qwen", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--input", required=True, choices=["time", "freq", "text", "ref", "tf"])
p.add_argument("--init", default="pretrained", choices=["pretrained", "random"], help="v14: random = same config, random weights")
p.add_argument("--shift_aug", type=float, default=0.0, help="v16: probability of the random time shift (0 = off)")
p.add_argument("--shift_min", type=int, default=3)
p.add_argument("--shift_max", type=int, default=20)
p.add_argument("--prompt", default="full", choices=["full", "none"], help="v15: none = signal tokens only in the user turn")
p.add_argument("--head", default="lm", choices=["lm", "cls"], help="v14: cls = new linear classification head on the last prompt token")
p.add_argument("--stage", default="sft", choices=["sft", "grpo", "sftc", "eval", "dump", "fresh", "route", "mech", "spec", "attr"])
p.add_argument("--route_db", type=float, default=10.0, help="v11 route: flag = L-STF periodicity SNR below this (dB)")
p.add_argument("--route_time", type=int, default=1, help="v11 route: 1 = with the time path, 0 = control")
p.add_argument("--route_q", type=float, default=0.25, help="v11 route: share of unflagged packets read as Tc per epoch")
p.add_argument("--lp_epochs", type=int, default=3, help="v11 route: epochs that train only the time projector")
p.add_argument("--route_epochs", type=int, default=8, help="v11 route: full post-training epochs (last one is kept)")
p.add_argument("--route_warmup", type=int, default=100, help="v11 route: warm-up steps of phase 2")
p.add_argument("--lr_new", type=float, default=2e-4, help="v11 route: lr of the time projector")
p.add_argument("--kd_time", default="", help="v11 route: teacher files for the time prompts")
p.add_argument("--time_proj_from", default="", help="v11 route: qwen_run.py checkpoint whose projector starts patch_t")
p.add_argument("--save_weights", type=int, default=1, help="v11 route: write the final weights")
p.add_argument("--mech_out", default="", help="v17 --stage mech: output .npz")
p.add_argument("--spec_out", default="", help="v18 --stage spec: output .npz")
p.add_argument("--spec_n", type=int, default=6000, help="v18 --stage spec: packets per set")
p.add_argument("--attr_out", default="", help="v20 --stage attr: output .npz")
p.add_argument("--attr_tx", type=int, default=4, help="v20 --stage attr: transmitter whose packets are attributed")
p.add_argument("--attr_bs", type=int, default=16, help="v20 --stage attr: batch size")
p.add_argument("--spec_set", default="v18", choices=["v18", "e35"], help="v19: condition list of --stage spec")
p.add_argument("--spec_sets", default="", help="v19: comma-separated sets (default v18: seen_same,CR,CRD; e35: seen_same,CR)")
p.add_argument("--fresh_out", default="", help="v9 --stage fresh: output .npz")
p.add_argument("--expect_json", default="", help="v9 --stage fresh: json of the --init_from run (accuracy check)")
p.add_argument("--expect_tol_pkts", type=int, default=0, help="v12: fresh check tolerance max(0.05, N packets)")
p.add_argument("--dump_out", default="", help="v8 --stage dump: output .npz")
p.add_argument("--kd", default="", help="v8: comma-separated teacher .npz files (from --stage dump / dump_ext.py)")
p.add_argument("--kd_tau", type=float, default=4.0)
p.add_argument("--kd_alpha", type=float, default=0.5, help="weight of the hard-label SFT loss; 1 - alpha on the KD term")
p.add_argument("--units", default="all", choices=["all", "rxA", "rxB", "day1", "day2"],
               help="training + model-selection packets of this stage (final evaluation is always the same)")
p.add_argument("--init_from", default="")
p.add_argument("--round", type=int, default=0)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--lr", type=float, default=0, help="default 1e-4 (sft) / 3e-6 (grpo)")
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=0, help="epoch cap; default 200 (sft) / 8 (grpo)")
p.add_argument("--patience", type=int, default=0, help="default 10 (sft) / 3 (grpo)")
p.add_argument("--warmup", type=int, default=200)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--micro", type=int, default=0)
p.add_argument("--freeze_embed", type=int, default=0, help="1 = freeze the token embeddings / tied lm_head "
               "(memory fallback; default: everything is trained)")
p.add_argument("--group", type=int, default=8)
p.add_argument("--beta", type=float, default=0.04)
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--text_n", type=int, default=128)
p.add_argument("--text_scale", type=float, default=45.0)
p.add_argument("--base_n", type=int, default=4000)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop training after this many steps")
p.add_argument("--eval_max", type=int, default=0, help="smoke test: evaluate at most this many samples per set")
p.add_argument("--eval_bs", type=int, default=128)
p.add_argument("--lora", type=int, default=0, help="0 = full fine-tuning (v2); r > 0 = frozen bf16 Qwen + rank-r "
               "LoRA on every Linear in the decoder layers (for Qwen3.5-4B)")
p.add_argument("--lora_alpha", type=float, default=0, help="LoRA scale alpha (default 2r)")
p.add_argument("--select", default="loss", choices=["loss", "acc"],
               help="sft only: best state + early stopping by validation loss (v2-v4) or by validation accuracy (v5)")
p.add_argument("--tag_extra", default="", help="appended to the output TAG")
p.add_argument("--wise", default="0.5,0.7,0.8,0.9,0.95,1.0", help="eval: interpolation weights of the fine-tuned "
               "language model (needs --init_from); empty = none")
p.add_argument("--soup", action="append", default=[], help="eval: comma-separated checkpoints to average (repeatable)")
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"], help="v10: WiSig subset (authors' protocol)")
p.add_argument("--hb_aug", type=float, default=0.0, help="v7: probability of the missing-band augmentation (0 = off)")
p.add_argument("--hb_thr", type=float, default=10.0, help="v7: deficit threshold in dB")
p.add_argument("--hb_min_bins", type=int, default=16, help="v7: in-band bins below threshold that make a receiver deficient")
a = p.parse_args()
assert not (a.lora and (a.input == "tf" or a.stage == "eval")), "v6 tf / eval are for full fine-tuning (no LoRA)"
assert a.stage != "eval" or a.init_from or a.soup, "--stage eval needs --init_from (for --wise) and/or --soup"
assert not a.hb_aug or (a.input == "freq" and a.stage == "sft"), "v7 --hb_aug is for --input freq, --stage sft"
assert a.dataset == "ManyRx" or (a.stage in ("sft", "dump", "fresh") and a.units == "all" and not a.hb_aug), \
    "v10 ManySig: sft / dump / fresh with --units all only"
assert a.stage != "dump" or (a.init_from and a.dump_out and not a.lora), "v8 --stage dump needs --init_from and --dump_out"
assert a.stage != "fresh" or (a.init_from and a.fresh_out and a.input in ("freq", "time") and not a.lora and not a.eval_max), \
    "v9 --stage fresh needs --init_from, --fresh_out, --input freq, full sets"
if a.stage == "fresh" and os.path.exists(a.fresh_out):
    sys.exit(f"{a.fresh_out} exists: not overwritten")
assert not a.kd or (a.stage in ("sft", "route") and not a.lora), "v8 --kd is for full fine-tuning SFT / v11 route"
assert a.init == "pretrained" or not a.lora, "v14: random init + LoRA is not a meaningful arm"
assert a.stage != "mech" or (a.init_from and a.mech_out and a.input in ("freq", "time") and not a.lora and not a.eval_max), \
    "v17 --stage mech needs --init_from, --mech_out, --input freq / time, full sets"
if a.stage == "mech" and os.path.exists(a.mech_out):
    sys.exit(f"{a.mech_out} exists: not overwritten")
assert a.stage != "spec" or (a.init_from and a.spec_out and a.input == "freq" and not a.lora and not a.eval_max
                             and a.head == "lm" and a.units == "all"), \
    "v18 --stage spec needs --init_from, --spec_out, --input freq, full fine-tuning, the LM head"
if a.stage == "spec" and os.path.exists(a.spec_out):
    sys.exit(f"{a.spec_out} exists: not overwritten")
assert a.stage != "attr" or (a.init_from and a.attr_out and a.input == "freq" and not a.lora and not a.eval_max
                             and a.head == "lm" and a.units == "all"), \
    "v20 --stage attr needs --init_from, --attr_out, --input freq, full fine-tuning, the LM head"
if a.stage == "attr" and os.path.exists(a.attr_out):
    sys.exit(f"{a.attr_out} exists: not overwritten")
assert not a.shift_aug or (a.stage == "sft" and a.input in ("freq", "time") and not a.hb_aug and not a.kd), \
    "v16 --shift_aug is for --stage sft, --input freq / time, without --hb_aug / --kd"
assert a.head == "lm" or (a.stage in ("sft", "fresh") and not a.kd and not a.lora and a.input != "text"), "v14 --head cls is for full fine-tuning SFT / fresh"
assert a.stage != "route" or (a.input == "freq" and a.init_from and a.kd and not a.lora and a.units == "all"
                              and a.dataset == "ManyRx" and (not a.route_time or (a.kd_time and a.time_proj_from))), \
    "v11 route: --input freq, --init_from, --kd, full fine-tuning, ManyRx; with the time path also --kd_time, --time_proj_from"
assert a.select == "loss" or a.stage == "sft", "--select acc is for sft (grpo / sftc already select by accuracy)"
if not a.lr:
    if a.lora:
        a.lr = 2e-4 if a.stage == "sft" else 3e-5
    else:
        a.lr = 1e-4 if a.stage == "sft" else 3e-6
if not a.epochs:
    a.epochs = 200 if a.stage == "sft" else 8
if not a.patience:
    a.patience = 10 if a.stage == "sft" else 3
assert a.stage in ("sft", "eval") or a.init_from, "grpo / sftc need --init_from (an sft checkpoint)"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # v10: diag_fan_errors' tables for the 12 ManySig receivers (authors' order)
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
MNAME = os.path.basename(os.path.normpath(a.qwen))
TAG = (f"lm_{a.input}_{a.stage}" + (f"_{a.units}" if a.units != "all" else "")
       + (f"_{MNAME}_lora{a.lora}" if a.lora else "") + ("_rand" if a.init == "random" else "")
       + ("_cls" if a.head == "cls" else "") + ("_noprompt" if a.prompt == "none" else "")
       + ("_saug" if a.shift_aug else "")
       + (f"_{a.tag_extra}" if a.tag_extra else "")
       + f"_r{a.round}_s{a.seed}")
t0 = time.time()
if os.path.exists(os.path.join(a.workdir, f"{TAG}.json")) and not a.max_steps:
    sys.exit(f"{TAG}.json already exists in {a.workdir}: not overwritten")


def log(msg):
    print(f"[qwen_lm {TAG} {time.time() - t0:7.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data (authors' functions, as in qwen_run.py)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
y_tr, y_va = y_tr.astype(np.int64), y_va.astype(np.int64)
log(f"train rx {rx_train}\n  test rx {rx_test}\n  train {x_tr.shape} val {x_va.shape}")

U = {(r, d): load_single_dataset(a.dataset, r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
uid_all = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in tr_units])
tidx, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
xt = np.concatenate([U[u][0] for u in tr_units])
yt = np.concatenate([U[u][1] for u in tr_units])
assert np.array_equal(yt[vidx], y_va) and np.allclose(xt[vidx], x_va), "val split differs from main.prepare_dataset"
assert np.array_equal(yt[tidx], y_tr) and np.allclose(xt[tidx], x_tr), "train split differs from main.prepare_dataset"
# v4: which training receivers / days this stage trains and selects on
_rs = np.random.RandomState(a.seed + 100 * a.round)
RX_B = sorted(int(r) for mdl in dfe.MODELS
              for grp in [[r for r in rx_train if dfe.RX_MODEL[r] == mdl]] if grp
              for r in _rs.permutation(grp)[:(int(round(len(grp) / 4)) if len(grp) >= 4 else int(len(grp) >= 2))])
RX_A = [int(r) for r in rx_train if r not in RX_B]


def unit_mask(uid):
    if a.units == "all":
        return np.ones(len(uid), bool)
    if a.units in ("rxA", "rxB"):
        return np.isin(uid // 10, RX_B) == (a.units == "rxB")
    return uid % 10 == int(a.units[-1])


MT, MV = unit_mask(uid_all[tidx]), unit_mask(uid_all[vidx])
RX_TRN = (uid_all[tidx][MT] // 10).astype(np.int64)   # v7: receiver of every training packet
x_tr, y_tr = x_tr[MT], y_tr[MT]
log(f"units {a.units}: rxA {RX_A} rxB {RX_B}; this stage trains on {len(y_tr)} packets, selects on {int(MV.sum())}")
SETS = {"seen_same": (xt[vidx], yt[vidx].astype(np.int64), uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    SETS[c] = (np.concatenate([U[u][0] for u in us]), np.concatenate([U[u][1] for u in us]).astype(np.int64),
               np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us]))
del U, xt, yt


def to_freq(x):
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / np.sqrt(z.shape[1])
    return np.stack([Z.real, Z.imag], 1).astype(np.float32)


def to_text(x):
    q = np.clip(np.rint(x[:, :, :a.text_n] * a.text_scale), -99, 99).astype(np.int64)
    return [" ".join(f"{i},{j}" for i, j in zip(r[0], r[1])) for r in q]


# ---------------------------------------------------------------- prompt and tokens
tok = AutoTokenizer.from_pretrained(a.qwen)
SIG = "<SIGNAL>"
ASK = f"Which transmitter (0-{TX - 1}) sent it? Answer with one digit."
if a.prompt == "none":   # v15: no natural-language text, signal tokens only
    assert a.input in ("time", "freq"), "v15 --prompt none is for --input time / freq"
    content = SIG
elif a.input in ("time", "freq"):
    content = f"Here is the preamble of a received WiFi packet: {SIG}\n{ASK}"
elif a.input == "tf":
    content = (f"Here is the preamble of a received WiFi packet.\nTime-domain samples: {SIG}\nSpectrum: {SIG}\n"
               f"{ASK}")
elif a.input == "text":
    content = (f"Here are the first {a.text_n} complex samples (I,Q as scaled integers) of a received WiFi packet "
               f"preamble: {SIG}\n{ASK}")
else:
    content = ("Reference packets from the known transmitters:\n"
               + "".join(f"Transmitter {k}: {SIG}\n" for k in range(TX))
               + f"Query packet: {SIG}\nWhich transmitter (0-9) sent the query packet? Answer with one digit.")
try:
    prompt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
except Exception as e:   # noqa: BLE001
    log(f"chat template failed ({e!r}); using the plain ChatML form")
    prompt = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
log("prompt: " + repr(prompt))
SEGS = [tok(s, add_special_tokens=False)["input_ids"] for s in prompt.split(SIG)]
N_SLOT = len(SEGS) - 1
DIG = []
for k in range(TX):
    ids = tok(str(k), add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"digit {k} is not one token: {ids}"
    DIG.append(ids[0])
EOS = tok.convert_tokens_to_ids("<|im_end|>")
assert isinstance(EOS, int) and EOS >= 0
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS
log(f"segments {[len(s) for s in SEGS]} slots {N_SLOT} digits {DIG} eos {EOS}")


class Data:
    """one evaluation/training set in model-ready form"""

    def __init__(self, x, y):
        self.y = y
        if a.input == "text":
            body = tok(to_text(x), add_special_tokens=False)["input_ids"]
            seqs = [SEGS[0] + b + SEGS[1] for b in body]
            self.plen = np.array([len(s) for s in seqs])
            L = int(self.plen.max()) + 2
            self.ids = np.full((len(seqs), L), PAD, np.int64)
            for i, s in enumerate(seqs):
                self.ids[i, :len(s)] = s
            self.x = None
        else:
            self.x = to_freq(x) if a.input == "freq" else x.astype(np.float32)
            self.xf = to_freq(x) if a.input == "tf" else None   # v6: second view (spectrum)

    def __len__(self):
        return len(self.y)


# ---------------------------------------------------------------- model
REF = [False]   # True while the GRPO reference forward runs (LoRA layers then use their frozen SFT copies)


class LoRALinear(nn.Module):
    """y = base(x) + (x A^T B^T) * alpha / r ; base frozen, B starts at 0 so the start is the pretrained model
    (same as qwen_run.py). A_ref / B_ref: frozen copies of the SFT adapters, used while REF[0] is True."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        self.A_ref = self.B_ref = None   # plain attributes: not in state_dict

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        A, B = (self.A_ref, self.B_ref) if REF[0] else (self.A, self.B)
        return self.base(x) + F.linear(F.linear(x, A), B) * self.scale


def add_lora(root, r, alpha):
    n = 0
    for name, mod in list(root.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, cname, LoRALinear(child, r, alpha))
                n += 1
    return n


class LMRFF(nn.Module):
    def __init__(self, qwen_dir):
        super().__init__()
        try:
            from transformers import Qwen3_5ForConditionalGeneration as Cls
        except ImportError:
            from transformers import AutoModelForImageTextToText as Cls
        if a.init == "random":   # v14: same config, the library's random initialisation (post_init ties lm_head)
            from transformers import AutoConfig
            full = Cls._from_config(AutoConfig.from_pretrained(qwen_dir))   # float32 (library default)
        else:
            full = Cls.from_pretrained(qwen_dir, dtype=torch.bfloat16 if a.lora else torch.float32)
        lm = full.model.language_model
        self.head = full.lm_head
        emb = lm.get_input_embeddings()
        self.tied = self.head.weight.data_ptr() == emb.weight.data_ptr()
        self.H = emb.weight.shape[1]
        self.emb_rms = float(emb.weight.detach().float().pow(2).mean().sqrt())
        self.lm = lm
        del full
        if a.grad_ckpt:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.n_lora = 0
        if a.lora:   # frozen Qwen (decoder, embeddings, lm_head); adapters created after freezing stay trainable
            self.lm.requires_grad_(False)
            self.head.requires_grad_(False)
            self.n_lora = add_lora(self.lm.layers, a.lora, a.lora_alpha or 2 * a.lora)
        self.V = self.head.weight.shape[0]
        if a.head == "cls":   # v14: new classification head (created before the projector, as in no other run)
            self.cls = nn.Linear(self.H, TX, bias=False)
            nn.init.normal_(self.cls.weight, std=0.02)
        if a.input != "text":
            self.patch = nn.Conv1d(2, self.H, kernel_size=16, stride=8)
            self.in_norm = nn.LayerNorm(self.H, elementwise_affine=False)
            self.gain = nn.Parameter(torch.tensor(self.emb_rms))
        if a.input == "tf":   # v6: separate projector for the spectrum view
            self.patch_f = nn.Conv1d(2, self.H, kernel_size=16, stride=8)
            self.gain_f = nn.Parameter(torch.tensor(self.emb_rms))
        if a.stage == "route":   # v11: time-domain path (created in both arms, so R and C draw the same torch RNG)
            self.patch_t = nn.Conv1d(2, self.H, kernel_size=16, stride=8)
            self.gain_t = nn.Parameter(torch.tensor(self.emb_rms))

    def sig(self, x, k=0):
        if k == 2:   # v11 route: time path
            return (self.in_norm(self.patch_t(x).transpose(1, 2).float()) * self.gain_t).float()
        patch, gain = (self.patch, self.gain) if k == 0 else (self.patch_f, self.gain_f)
        return (self.in_norm(patch(x).transpose(1, 2).float()) * gain).float()

    def answer_logits(self, emb, pos):
        """emb (B, L, H) with the answer tokens appended; pos (B,) index of the last prompt token.
        Returns logits (float32) predicting the digit (at pos) and <|im_end|> (at pos + 1)."""
        h = self.lm(inputs_embeds=emb, use_cache=False).last_hidden_state
        ar = torch.arange(len(pos), device=h.device)
        if a.head == "cls":   # v14: class logits in the digit columns, -1e4 elsewhere (second output unused)
            c = self.cls(h[ar, pos]).float()
            full = torch.full((len(pos), self.V), -1e4, device=h.device, dtype=torch.float32)
            full[:, torch.tensor(DIG, device=h.device)] = c
            return full, full
        return self.head(h[ar, pos]).float(), self.head(h[ar, pos + 1]).float()


SEG_T = None
REF_POOL = None   # (x tensor on GPU, list of index tensors per class) for --input ref


def gather(d, idx, ref_rng=None, aug=False):
    """model-independent raw inputs for samples idx of Data d (reference packets are drawn HERE, once, so policy
    and reference model in GRPO see exactly the same prompt)"""
    y = torch.from_numpy(d.y[idx]).cuda()
    ans = torch.stack([torch.tensor(DIG, device="cuda")[y], torch.full_like(y, EOS)], 1)
    B = len(idx)
    if a.input == "text":
        ids = torch.from_numpy(d.ids[idx]).cuda()
        plen = torch.from_numpy(d.plen[idx]).cuda()
        ar = torch.arange(B, device="cuda")
        ids[ar, plen] = ans[:, 0]
        ids[ar, plen + 1] = ans[:, 1]
        return dict(ids=ids, pos=plen - 1, y=y)
    xs = [torch.from_numpy(shift_batch(idx) if (aug and a.shift_aug) else
                           (hb_batch(d.x[idx], idx) if aug else d.x[idx])).cuda()]
    if a.input == "tf":
        xs.append(torch.from_numpy(d.xf[idx]).cuda())
    if a.input == "ref":
        xr, cls_idx = REF_POOL
        refs = []
        for k in range(TX):
            n = len(cls_idx[k])
            j = torch.from_numpy(ref_rng.randint(0, n, B)).cuda() if ref_rng is not None else \
                torch.randint(0, n, (B,), device="cuda")
            refs.append(xr[cls_idx[k][j]])
        xs = refs + xs
    plen = sum(len(s) for s in SEGS) + 31 * len(xs)
    return dict(xs=xs, ans=ans, pos=torch.full((B,), plen - 1, device="cuda", dtype=torch.long), y=y)


def embed(model, g):
    """inputs_embeds (answer = true digit appended, teacher forcing; causal, so the digit logits never see it)"""
    E = model.lm.get_input_embeddings()
    if "ids" in g:
        return E(g["ids"])
    B = len(g["y"])
    parts = []
    for i, s in enumerate(SEG_T):
        parts.append(E(s).unsqueeze(0).expand(B, -1, -1))
        if i < len(g["xs"]):
            parts.append(model.sig(g["xs"][i], i if a.input == "tf" else 0).to(parts[0].dtype))
    parts.append(E(g["ans"]))
    return torch.cat(parts, 1)


def build(model, d, idx, ref_rng=None):
    g = gather(d, idx, ref_rng)
    return embed(model, g), g["pos"], g["y"]


def sft_loss(ld, le, y):
    if a.head == "cls":   # v14: cross-entropy over the classes only (ld is -1e4 outside the digit columns)
        return F.cross_entropy(ld, torch.tensor(DIG, device="cuda")[y])
    return 0.5 * (F.cross_entropy(ld, torch.tensor(DIG, device="cuda")[y]) +
                  F.cross_entropy(le, torch.full_like(y, EOS)))


@torch.no_grad()
def evaluate(model, d, n_max=0, fixed_refs=True):
    """returns loss, restricted acc, free acc, digit probs (n, 10), restricted pred, free-correct mask, sample index.
    A subset (n_max < len) is a fixed random draw: the sets are ordered by (receiver, day, tx), so the first n
    samples would cover only a few receivers/transmitters."""
    model.eval()
    n = len(d) if not n_max else min(n_max, len(d))
    sel = np.arange(n) if n == len(d) else np.sort(np.random.RandomState(0).permutation(len(d))[:n])
    rng = np.random.RandomState(12345) if (a.input == "ref" and fixed_refs) else None
    tot, P, OKF = 0.0, [], []
    dig = torch.tensor(DIG, device="cuda")
    for i in range(0, n, a.eval_bs):
        idx = sel[i:i + a.eval_bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pos, y = build(model, d, idx, rng)
            ld, le = model.answer_logits(emb, pos)
        tot += sft_loss(ld, le, y).item() * len(idx)
        P.append(torch.softmax(ld[:, dig], 1).cpu().numpy())
        OKF.append((ld.argmax(1) == dig[y]).cpu().numpy())
    P, okf = np.concatenate(P), np.concatenate(OKF)
    pred = P.argmax(1)
    return tot / n, 100 * float((pred == d.y[sel]).mean()), 100 * float(okf.mean()), P, pred, okf, sel


# ---------------------------------------------------------------- build everything
D_tr = Data(x_tr, y_tr)
SA = {"seen": 0, "shifted": 0, "calls": 0}
if a.shift_aug:   # v16: time-domain copy of the training packets (authors' power normalisation already applied)
    D_tr.xt = np.ascontiguousarray(x_tr, dtype=np.float32)
    SA_RNG = np.random.RandomState(a.seed + 7)


def shift_batch(idx):
    """v16: training packets idx of D_tr -> randomly shifted, re-normalised, converted to the model input"""
    x = D_tr.xt[idx].copy()
    n = x.shape[-1]
    pick = np.nonzero(SA_RNG.rand(len(idx)) < a.shift_aug)[0]
    for i in pick:
        s_ = int(SA_RNG.randint(a.shift_min, a.shift_max + 1)) * (1 if SA_RNG.rand() < 0.5 else -1)
        y_ = np.zeros_like(x[i])
        if s_ > 0:
            y_[:, s_:] = x[i, :, :n - s_]
        else:
            y_[:, :n + s_] = x[i, :, -s_:]
        x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / n)
    SA["seen"] += len(idx)
    SA["shifted"] += len(pick)
    SA["calls"] += 1
    if SA["calls"] <= 3:
        log(f"  shift_aug check: {len(pick)}/{len(idx)} shifted; mean power after {float((x ** 2).sum((1, 2)).mean() / n):.4f}")
    return (to_freq(x) if a.input == "freq" else x).astype(np.float32)


D = {c: Data(SETS[c][0], SETS[c][1]) for c in dfe.CONDS}
D_SEL = D["seen_same"] if a.units == "all" else Data(SETS["seen_same"][0][MV], SETS["seen_same"][1][MV])
if a.input == "text":
    log(f"text lengths: train max {D_tr.ids.shape[1]} median {int(np.median(D_tr.plen))}")
log(f"data ready ({time.time() - t0:.0f}s)")


def xsum(x):   # v8: checksum of the raw training IQ (same packets, same order) shared with dump_ext.py
    x = x.astype(np.float64)
    return np.array([len(x), x.sum(), (x[:, :, ::7] ** 2).sum(), (x[:, 0, :16] * np.arange(1, 17)).sum()])


KD_T, KD_INFO = None, None
if a.kd:
    _P = []
    KD_INFO = dict(files=a.kd.split(","), tau=a.kd_tau, alpha=a.kd_alpha, teachers=[])
    for fn in KD_INFO["files"]:
        z = np.load(fn, allow_pickle=True)
        assert np.array_equal(z["y_tr"].astype(np.int64), D_tr.y), f"{fn}: training labels differ"
        assert np.allclose(z["xsum"], xsum(x_tr), rtol=1e-6, atol=1e-3), f"{fn}: training packets differ"
        lt = z["logits_tr"].astype(np.float64)
        q = np.exp((lt - lt.max(1, keepdims=True)) / a.kd_tau)
        q /= q.sum(1, keepdims=True)
        _P.append(q)
        KD_INFO["teachers"].append(dict(file=fn, train_acc=float((lt.argmax(1) == D_tr.y).mean() * 100),
                                        val_acc=float((z["logits_va"].argmax(1) == z["y_va"]).mean() * 100)
                                        if "logits_va" in z.files else None))
    _T = np.mean(_P, 0)
    KD_INFO.update(ens_train_acc=float((_T.argmax(1) == D_tr.y).mean() * 100),
                   mean_true_prob=float(_T[np.arange(len(_T)), D_tr.y].mean()), mean_max_prob=float(_T.max(1).mean()),
                   mean_entropy=float(-(_T * np.log(_T + 1e-12)).sum(1).mean()))
    KD_T = torch.from_numpy(_T.astype(np.float32)).cuda()
    del _P, _T
    log("kd teachers: " + "; ".join(f"{t['file'].split('/')[-1]} train {t['train_acc']:.2f} val {t['val_acc']}"
                                    for t in KD_INFO["teachers"]))
    log(f"kd target (tau {a.kd_tau}): ensemble train acc {KD_INFO['ens_train_acc']:.2f}, mean prob of the true "
        f"class {KD_INFO['mean_true_prob']:.3f}, mean max prob {KD_INFO['mean_max_prob']:.3f}, mean entropy "
        f"{KD_INFO['mean_entropy']:.3f} nats (uniform = {np.log(10):.3f})")


# ---------------------------------------------------------------- v7 missing-band augmentation (numpy only)
FREQ = (np.arange(256) - 128) * 25.0 / 256   # MHz of the centred FFT bins (WiSig: 25 Msps)
INB, OOB = np.abs(FREQ) <= 8.3, np.abs(FREQ) > 8.3


def hb_detect(L, rx, rxs, thr, min_bins, inb):
    """L (N, 256) log power (dB) of training packets, rx (N,) their receivers, rxs the training receivers.
    Returns (deficient receivers, band mask (256,), per-receiver table)."""
    P = np.stack([L[rx == r].mean(0) for r in rxs])   # (n_rx, 256)
    dfc = P - np.median(P, 0)
    nb = (dfc[:, inb] < -thr).sum(1)
    bad = [int(r) for r, n in zip(rxs, nb) if n >= min_bins]
    band = np.zeros(L.shape[1], bool)
    if bad:
        k = np.nonzero(inb & (np.median(dfc[[list(rxs).index(r) for r in bad]], 0) < -thr))[0]
        band[k.min():k.max() + 1] = True   # contiguous span: between the STF tones the normal level is already
        #                                     close to the floor, so those bins pass the threshold only partly
    table = [dict(rx=int(r), n_bins=int(n), mean_deficit_in_band=float(dfc[i, inb].mean())) for i, (r, n) in
             enumerate(zip(rxs, nb))]
    return bad, band, table


def hb_apply(xb, ok, u, noise, p, band, oob):
    """xb (B, 2, 256) centred spectrum (re, im); ok (B,) packet may be augmented; u (B,) uniform draws; noise
    (B, 2, n_band) standard normal draws. Returns (augmented copy, picked mask)."""
    xb = xb.copy()
    pick = ok & (u < p)
    if pick.any():
        z = xb[pick].astype(np.float64)
        p0 = (z ** 2).sum((1, 2))
        fl = np.median((z[:, :, oob] ** 2).sum(1), 1) / np.log(2)   # noise floor: median |Z|^2 / ln 2 (exponential),
        #                                     robust to the few out-of-band spurs that inflate the plain mean
        z[:, :, band] = noise[pick] * np.sqrt(fl / 2)[:, None, None]
        z *= np.sqrt(p0 / (z ** 2).sum((1, 2)))[:, None, None]
        xb[pick] = z.astype(xb.dtype)
    return xb, pick


HB = None
if a.hb_aug:
    _L = 10 * np.log10((D_tr.x.astype(np.float64) ** 2).sum(1) + 1e-12)
    _bad, HB_BAND, _tab = hb_detect(_L, RX_TRN, rx_train, a.hb_thr, a.hb_min_bins, INB)
    del _L
    HB_OK = ~np.isin(RX_TRN, _bad)
    HB_RNG = np.random.RandomState(a.seed + 7)
    _f = FREQ[HB_BAND]
    HB = dict(p=a.hb_aug, thr=a.hb_thr, min_bins=a.hb_min_bins, deficient_rx=_bad, n_band=int(HB_BAND.sum()),
              band_mhz=[float(_f.min()), float(_f.max())] if len(_f) else None, table=_tab,
              n_ok_packets=int(HB_OK.sum()), n_train=int(len(HB_OK)), picked=0, seen=0)
    log(f"hb: deficient training receivers {_bad}, band {HB['n_band']} bins {HB['band_mhz']} MHz, "
        f"{HB['n_ok_packets']} of {HB['n_train']} training packets can be augmented (p {a.hb_aug})")
    for t_ in _tab:
        log(f"  hb rx {t_['rx']:2d}: {t_['n_bins']:3d} bins below -{a.hb_thr:g} dB, mean in-band deficit "
            f"{t_['mean_deficit_in_band']:+.1f} dB")
    if not _bad:
        log("hb: no deficient training receiver, augmentation OFF")
        a.hb_aug = 0.0


def hb_batch(xb, idx):
    """training batch of D_tr packets idx -> augmented copy (separate RNG; the first 3 calls log a check)"""
    u = HB_RNG.rand(len(idx))
    noise = HB_RNG.standard_normal((len(idx), 2, int(HB_BAND.sum())))
    out, pick = hb_apply(xb, HB_OK[idx], u, noise, a.hb_aug, HB_BAND, OOB)
    HB["picked"] += int(pick.sum())
    HB["seen"] += len(idx)
    if HB["seen"] <= 3 * a.bs and pick.any():
        Lo = 10 * np.log10((out[pick].astype(np.float64) ** 2).sum(1) + 1e-12)
        Li = 10 * np.log10((xb[pick].astype(np.float64) ** 2).sum(1) + 1e-12)
        log(f"  hb check: {int(pick.sum())}/{len(idx)} augmented; band minus out-of-band dB before "
            f"{(Li[:, HB_BAND].mean(1) - Li[:, OOB].mean(1)).mean():+.1f}, after "
            f"{(Lo[:, HB_BAND].mean(1) - Lo[:, OOB].mean(1)).mean():+.1f}; power ratio after/before "
            f"{float(((out[pick].astype(np.float64) ** 2).sum((1, 2)) / (xb[pick].astype(np.float64) ** 2).sum((1, 2))).mean()):.4f}")
    return out

model = LMRFF(a.qwen).cuda()
# v6 --stage eval: the pretrained language-model weights (before any checkpoint is loaded), fp32 on the CPU
BASE = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k.startswith("lm.")} \
    if a.stage == "eval" else None
SEG_T = [torch.tensor(s, dtype=torch.long, device="cuda") for s in SEGS]
if a.input == "ref":
    xr = torch.from_numpy(x_tr.astype(np.float32)).cuda()
    yr = torch.from_numpy(y_tr).cuda()
    REF_POOL = (xr, [torch.nonzero(yr == k).squeeze(1) for k in range(TX)])
SKIP = {"head.weight"} if model.tied else set()   # tied to lm.embed_tokens.weight: stored once
if a.lora:   # checkpoints hold only the trainable tensors (LoRA + projector); the frozen Qwen comes from --qwen
    TRAINABLE = {n for n, q in model.named_parameters() if q.requires_grad}
    SKIP = set(model.state_dict().keys()) - TRAINABLE


ROUTE_NEW = {"patch_t.weight", "patch_t.bias", "gain_t"} if a.stage == "route" else set()


def load_state(sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= (SKIP | (ROUTE_NEW - set(sd))), (missing, unexpected)
    if a.lora:
        assert set(sd.keys()) == TRAINABLE, "LoRA checkpoint does not match this model's trainable tensors"


if a.init_from:
    ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
    load_state(ck["state"])
    log(f"loaded {a.init_from} (epoch {ck.get('epoch')})")
if a.freeze_embed:
    model.lm.get_input_embeddings().requires_grad_(False)
    model.head.requires_grad_(False)
train_params = [q for q in model.parameters() if q.requires_grad]
n_par = sum(q.numel() for q in model.parameters())
log(f"model {MNAME} H={model.H} emb_rms={model.emb_rms:.4f} tied lm_head {model.tied} params {n_par / 1e6:.1f} M "
    f"(trainable {sum(q.numel() for q in train_params) / 1e6:.2f} M, LoRA modules {model.n_lora}) "
    f"layers {len(model.lm.layers)} torch {torch.__version__}")


class RefView:
    """GRPO reference for LoRA runs: shares the frozen Qwen with the policy; the SFT adapters (copied into every
    LoRALinear's A_ref / B_ref) and a copy of the SFT projector stand in for a second model. eval mode during the
    reference forward, as v2's separate reference model; REF and the mode are restored before the policy's backward
    (the non-reentrant checkpoint recomputation of the policy then uses the policy adapters)."""

    def __init__(self, m):
        self.m = m
        for mod in m.lm.modules():
            if isinstance(mod, LoRALinear):
                mod.A_ref, mod.B_ref = mod.A.detach().clone(), mod.B.detach().clone()
        if a.input != "text":
            self.patch = copy.deepcopy(m.patch).requires_grad_(False)
            self.in_norm = m.in_norm   # no parameters
            self.gain = m.gain.detach().clone()

    @property
    def lm(self):
        return self.m.lm

    def sig(self, x, k=0):
        assert k == 0
        return (self.in_norm(self.patch(x).transpose(1, 2).float()) * self.gain).float()

    def answer_logits(self, emb, pos):
        was = self.m.training
        self.m.eval()
        REF[0] = True
        try:
            return self.m.answer_logits(emb, pos)
        finally:
            REF[0] = False
            self.m.train(was)


ref_model = None
if a.stage == "grpo":
    if a.lora:
        ref_model = RefView(model)
    else:
        ref_model = copy.deepcopy(model).eval()   # fp32 like the policy: KL is exactly 0 at the start
        ref_model.requires_grad_(False)

base = {}
if a.stage == "sft" and a.base_n:
    for c in ("seen_same", "CR"):
        nb = min(a.base_n, a.eval_max or a.base_n)
        bl, bacc, bfree, *_ = evaluate(model, D[c], nb)
        base[c] = dict(n=nb, loss=bl, acc=bacc, free=bfree)
        log(f"base (untrained) {c}: n {nb} acc {bacc:.2f} free {bfree:.2f} loss {bl:.3f}")

# ---------------------------------------------------------------- evaluation (clean only in this round)
def final_eval(state, ptag, label):
    load_state(state)
    ent = {"cond": {}}
    P, Y, UI, CI = [], [], [], []
    for ci, c in enumerate(dfe.CONDS):
        d = D[c]
        loss, acc, free, pr, pred, okf, sel = evaluate(model, d, a.eval_max)
        n = len(pred)
        uid, yy = SETS[c][2][sel], d.y[sel]
        ent["cond"][c] = dict(n=n, loss=loss, acc=acc, free=free, overall=dfe.by_model(pred == yy, uid),
                              units=dfe.unit_table(pred, yy, uid))
        P.append(pr.astype(np.float16)), Y.append(yy.astype(np.int8)), UI.append(uid.astype(np.int16))
        CI.append(np.full(n, ci, np.int8))
    np.savez_compressed(os.path.join(a.workdir, f"probs_{ptag}.npz"), probs=np.concatenate(P),
                        label=np.concatenate(Y), unit=np.concatenate(UI), cond=np.concatenate(CI),
                        cond_names=np.array(dfe.CONDS))
    log(f"eval {label} " + " ".join(f"{c} {ent['cond'][c]['acc']:.2f}(free {ent['cond'][c]['free']:.2f})"
                                    for c in dfe.CONDS))
    return ent


# ---------------------------------------------------------------- v6 --stage eval: weight-space ensembles, no training
if a.stage == "attr":   # v20: experiment 37 B (input attribution of model B for one transmitter's packets)
    model.eval()
    _, acc_cr, *_ = evaluate(model, D["CR"])
    AI = dict(init_from=a.init_from, expect_json=a.expect_json, attr_tx=a.attr_tx, cr_acc_full=acc_cr, sets={})
    if a.expect_json:
        _ref = json.load(open(a.expect_json))["res"][f"r{a.round}_s{a.seed}"]["cond"]["CR"]["acc"]
        AI["cr_acc_json"] = _ref
        assert abs(acc_cr - _ref) <= max(0.05, 100 * 3 / len(D["CR"].y)), f"CR {acc_cr} vs json {_ref}: wrong checkpoint or path"
    log(f"attr: CR full {acc_cr:.4f} (json {AI.get('cr_acc_json')})")
    model.requires_grad_(False)
    dig = torch.tensor(DIG, device="cuda")
    OUT = {}
    for c in ("CR", "CRD"):
        idx = np.nonzero(D[c].y == a.attr_tx)[0]
        A_, M_, P_, J_ = [], [], [], []
        for i in range(0, len(idx), a.attr_bs):
            jj = idx[i:i + a.attr_bs]
            g = gather(D[c], jj)
            xb = g["xs"][0].detach().clone().requires_grad_(True)
            g["xs"] = [xb]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld, _le = model.answer_logits(embed(model, g), g["pos"])
            lgd = ld[:, dig].float()
            oth = lgd.masked_fill(torch.arange(TX, device="cuda")[None] == a.attr_tx, -1e9)
            jstar = oth.argmax(1)
            mrg = lgd[:, a.attr_tx] - oth.gather(1, jstar[:, None]).squeeze(1)
            mrg.sum().backward()
            A_.append((xb.grad * xb.detach()).sum(1).float().cpu().numpy())
            M_.append(mrg.detach().cpu().numpy()); P_.append(lgd.argmax(1).cpu().numpy()); J_.append(jstar.cpu().numpy())
        OUT.update({f"{c}_idx": idx.astype(np.int32), f"{c}_unit": SETS[c][2][idx].astype(np.int16), f"{c}_attr": np.concatenate(A_).astype(np.float32),
                    f"{c}_margin": np.concatenate(M_).astype(np.float32), f"{c}_pred": np.concatenate(P_).astype(np.int8),
                    f"{c}_comp": np.concatenate(J_).astype(np.int8)})
        AI["sets"][c] = dict(n=int(len(idx)), acc=float(100 * (OUT[f"{c}_pred"] == a.attr_tx).mean()))
        log(f"attr {c}: {len(idx)} packets of tx {a.attr_tx}, accuracy {AI['sets'][c]['acc']:.2f}")
    np.savez_compressed(a.attr_out, info=np.array(json.dumps(AI)), **OUT)
    log(f"attr -> {a.attr_out}")
    log("DONE")
    sys.exit(0)

if a.stage == "spec":   # v18: experiment 34 (inference only): which part of the spectrum the model uses
    model.eval()
    SI = dict(init_from=a.init_from, expect_json=a.expect_json, spec_n=a.spec_n, shift=[a.shift_min, a.shift_max],
              inband_k=84, low_k=32, sets={})
    _, acc_cr, *_ = evaluate(model, D["CR"])
    SI["cr_acc_full"] = acc_cr
    if a.expect_json:
        _ref = json.load(open(a.expect_json))["res"][f"r{a.round}_s{a.seed}"]["cond"]["CR"]["acc"]
        SI["cr_acc_json"] = _ref
        assert abs(acc_cr - _ref) <= max(0.05, 100 * 3 / len(D["CR"].y)), f"CR {acc_cr} vs json {_ref}: wrong checkpoint or path"
    log(f"spec: CR full {acc_cr:.4f} (json {SI.get('cr_acc_json')})")

    class XData:
        def __init__(self, x, y):
            self.x, self.y, self.xf = np.ascontiguousarray(x, dtype=np.float32), y, None

        def __len__(self):
            return len(self.y)

    COND = (["none", "randphase", "mag", "phaseonly", "tshift", "inband", "outband", "low32"] if a.spec_set == "v18" else
            ["none"] + [f"cshift_{t}" for t in (1, 2, 4, 8, 16)] + [f"zshift_{t}" for t in (4, 8, 16)]
            + ["smoothgain", "roughgain", "smoothphase", "randphase"])
    SI["spec_set"] = a.spec_set
    NS = SETS["CR"][0].shape[-1]
    KF = np.rint(np.fft.fftshift(np.fft.fftfreq(NS)) * NS).astype(int)
    assert KF.min() == -NS // 2 and KF.max() == NS // 2 - 1

    KI = np.arange(NS)
    DCT4 = np.stack([np.cos(np.pi * m * (KI + 0.5) / NS) for m in range(1, 5)])   # (4, NS) smooth basis

    def field(rng, n, smooth):   # (n, NS) random field over the bins, zero mean and unit std per packet
        f = rng.randn(n, 4) @ DCT4 if smooth else rng.randn(n, NS)
        f = f - f.mean(1, keepdims=True)
        return f / f.std(1, keepdims=True)

    def shifted(xt, rng, s_abs, circular):   # time-domain shift by +/- s_abs (sign at random per packet)
        x = xt.astype(np.float32).copy()
        for i in range(len(x)):
            s_ = s_abs * (1 if rng.rand() < 0.5 else -1)
            if circular:
                x[i] = np.roll(x[i], s_, axis=-1)
                continue
            y_ = np.zeros_like(x[i])
            if s_ > 0:
                y_[:, s_:] = x[i, :, :NS - s_]
            else:
                y_[:, :NS + s_] = x[i, :, -s_:]
            x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / NS)
        return to_freq(x)

    def spec_input(cname, xt, F, rng):
        if cname == "none":
            return F
        if cname.startswith("cshift_") or cname.startswith("zshift_"):
            return shifted(xt, rng, int(cname.split("_")[1]), cname.startswith("c"))
        if cname in ("smoothgain", "roughgain", "smoothphase"):
            Z = F[:, 0].astype(np.float64) + 1j * F[:, 1]
            sm = cname != "roughgain"
            if cname == "smoothphase":
                Z = Z * np.exp(1j * np.pi * field(rng, len(Z), True))
            else:
                Z = Z * 10 ** (1.5 * field(rng, len(Z), sm) / 20) * np.exp(1j * 1.0 * field(rng, len(Z), sm))
            return np.stack([Z.real, Z.imag], 1).astype(np.float32)
        if cname == "tshift":   # as shift_batch, every packet
            x = xt.astype(np.float32).copy()
            for i in range(len(x)):
                s_ = int(rng.randint(a.shift_min, a.shift_max + 1)) * (1 if rng.rand() < 0.5 else -1)
                y_ = np.zeros_like(x[i])
                if s_ > 0:
                    y_[:, s_:] = x[i, :, :NS - s_]
                else:
                    y_[:, :NS + s_] = x[i, :, -s_:]
                x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / NS)
            return to_freq(x)
        Z = F[:, 0].astype(np.float64) + 1j * F[:, 1]
        if cname == "randphase":
            Z = np.abs(Z) * np.exp(1j * rng.uniform(0, 2 * np.pi, Z.shape))
        elif cname == "mag":
            Z = np.abs(Z).astype(np.complex128)
        elif cname == "phaseonly":
            Z = np.sqrt((np.abs(Z) ** 2).mean(1, keepdims=True)) * np.exp(1j * np.angle(Z))
        elif cname == "inband":
            Z = Z * (np.abs(KF) <= 84)
        elif cname == "outband":
            Z = Z * (np.abs(KF) > 84)
        elif cname == "low32":
            Z = Z * (np.abs(KF) <= 32)
        else:
            raise ValueError(cname)
        return np.stack([Z.real, Z.imag], 1).astype(np.float32)

    OUT = {}
    SETS_SPEC = tuple(a.spec_sets.split(",")) if a.spec_sets else (("seen_same", "CR", "CRD") if a.spec_set == "v18" else ("seen_same", "CR"))
    SI["spec_sets"] = list(SETS_SPEC)
    for si, c in enumerate(SETS_SPEC):
        xt_all, y_all, u_all = SETS[c]
        nn_ = min(a.spec_n, len(y_all))
        sel = np.sort(np.random.RandomState(0).permutation(len(y_all))[:nn_])   # = evaluate()'s fixed subset
        F0 = D[c].x[sel]
        assert np.allclose(F0, to_freq(xt_all[sel]), atol=1e-5), f"{c}: spectrum of the subset differs"
        SI["sets"][c] = {}
        OUT.update({f"{c}_sel": sel.astype(np.int32), f"{c}_y": y_all[sel].astype(np.int8), f"{c}_unit": u_all[sel].astype(np.int16)})
        for ki, cname in enumerate(COND):
            rng = np.random.RandomState(1000 + 100 * si + ki)
            Fc = spec_input(cname, xt_all[sel], F0, rng)
            _, acc_k, free_k, pr_k, *_ = evaluate(model, XData(Fc, y_all[sel]))
            SI["sets"][c][cname] = dict(acc=acc_k, free=free_k, n=int(nn_))
            OUT[f"{c}_{cname}_probs"] = pr_k.astype(np.float16)
            log(f"spec {c} {cname}: acc {acc_k:.2f} (free {free_k:.2f}) n {nn_}")
    np.savez_compressed(a.spec_out, info=np.array(json.dumps(SI)), **OUT)
    log(f"spec -> {a.spec_out}")
    log("DONE")
    sys.exit(0)

if a.stage == "mech":   # v17: experiment 30 mechanism analyses (inference only)
    import hashlib  # noqa: E402
    import importlib.util  # noqa: E402

    def load_here(name):   # by absolute path: never a same-named copy inside --code
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]
    fdat, _m1 = load_here("fresh_data2")
    rse, _m2 = load_here("resync_eval")
    mc, _m3 = load_here("mech_common")
    model.eval()
    model.lm.config._attn_implementation = "eager"
    FULL = [i for i, t in enumerate(model.lm.config.layer_types) if t == "full_attention"]
    xc, yc, uc = SETS["CR"][0], SETS["CR"][1], SETS["CR"][2]
    s0 = fdat.snr0(xc)
    cls_ = rse.estimate(rse.to_complex(xc).astype(np.complex128))["cls"]
    GOOD, BAD = mc.pick((cls_ == 0) & (s0 >= 10), 400, 0), mc.pick(s0 < 10, 400, 1)
    OCC = mc.pick((cls_ == 0) & (s0 >= 10), 1000, 2)
    L0 = len(SEGS[0])
    dig_m = torch.tensor(DIG, device="cuda")
    log(f"mech: CR {len(yc)}; good {len(GOOD)} bad {len(BAD)} occ {len(OCC)}; signal tokens at {L0}..{L0 + 30}; full-attention layers {FULL}")

    def mech_batches(xs, ys, att=False):
        d = Data(xs, ys)
        for i in range(0, len(ys), a.eval_bs):
            jj = np.arange(i, min(i + a.eval_bs, len(ys)))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                emb, pos, y = build(model, d, jj)
                o = model.lm(inputs_embeds=emb, use_cache=False, output_attentions=att, output_hidden_states=att)
                hp = o.last_hidden_state[torch.arange(len(pos), device=emb.device), pos]
                lg_ = model.cls(hp).float() if a.head == "cls" else model.head(hp).float()[:, dig_m]
            yield jj, o, hp.float(), lg_.argmax(1).cpu().numpy()

    Fm, Pm = [], []
    for jj, o, hp, pr in mech_batches(xc, yc):
        Fm.append(hp.cpu().numpy())
        Pm.append(pr)
    Fm, Pm = np.concatenate(Fm), np.concatenate(Pm)
    MI = dict(init_from=a.init_from, init=a.init, head=a.head, prompt=a.prompt, full_attention_layers=FULL, signal_offset=L0,
              modules=dict(fresh_data=_m1, resync_eval=_m2, mech_common=_m3), cr_acc=float(100 * (Pm == yc).mean()),
              n=dict(cr=int(len(yc)), good=int(len(GOOD)), bad=int(len(BAD)), occ=int(len(OCC))))
    if a.expect_json:
        _ref = json.load(open(a.expect_json))["res"][f"r{a.round}_s{a.seed}"]["cond"]["CR"]["acc"]
        MI["cr_acc_json"] = _ref
        assert abs(MI["cr_acc"] - _ref) <= max(0.05, 100 * 3 / len(yc)), f"CR {MI['cr_acc']} vs json {_ref}: wrong checkpoint or path"
    Z, ev = mc.pca(Fm, 64)
    A = mc.Acc()
    for sub, idx in (("good", GOOD), ("bad", BAD)):
        for jj, o, hp, pr in mech_batches(xc[idx], yc[idx], att=True):
            atts = [t for t in o.attentions if t is not None] if o.attentions is not None else []
            if len(atts) != len(FULL):
                raise RuntimeError(f"expected {len(FULL)} attention maps, got {len(atts)} of {len(o.attentions or [])}")
            A.add(f"attn_{sub}", np.stack([mc.attn_lags(t, L0) for t in atts]), len(jj))
            A.add(f"hid_{sub}", np.stack([mc.hid_lags(t, L0) for t in o.hidden_states]), len(jj))
            A.add(f"acc_{sub}", float((pr == yc[idx][jj]).mean()), len(jj))
    occ = {}
    for off in (None,) + mc.OFFSETS:
        xo = xc[OCC] if off is None else mc.occlude(xc[OCC], off)
        okn = sum(int((pr == yc[OCC][jj]).sum()) for jj, o, hp, pr in mech_batches(xo, yc[OCC]))
        occ["none" if off is None else str(off)] = 100 * okn / len(OCC)
    pi5 = mc.period_index(A.mean("attn_good"))
    MI.update(acc_good=100 * float(A.mean("acc_good")), acc_bad=100 * float(A.mean("acc_bad")), occlusion=occ,
              pi5_good_max=float(pi5.max()), heads_pi5_gt_1p5=int((pi5 > 1.5).sum()), pca_ev64=float(ev.sum()))
    log("mech: " + json.dumps(MI))
    np.savez_compressed(a.mech_out, info=np.array(json.dumps(MI)), y=yc.astype(np.int8), unit=uc.astype(np.int16),
                        snr0=s0.astype(np.float32), cls=cls_.astype(np.int8), feat=Z, ev=ev,
                        attn_good=A.mean("attn_good"), attn_bad=A.mean("attn_bad"),
                        hid_good=A.mean("hid_good"), hid_bad=A.mean("hid_bad"))
    log(f"mech -> {a.mech_out}")
    log("DONE")
    sys.exit(0)

if a.stage == "fresh":   # v9: evaluation only (no training): fresh packets 101-200 and re-synchronised windows
    import hashlib  # noqa: E402
    import importlib.util  # noqa: E402
    from utils.load_data import preprocessing as authors_pre  # noqa: E402

    def load_here(name):   # by absolute path: never a same-named copy inside --code
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]
    fdat, _m1 = load_here("fresh_data2")
    rse, _m2 = load_here("resync_eval")
    model.eval()
    FI = dict(init_from=a.init_from, expect_json=a.expect_json, T=rse.T_REF, flag_db=10.0, checks={}, sets={},
              resync_rule=dict(thr=rse.THR, min_run=rse.MIN_RUN, tol=rse.TOL, agree=rse.AGREE),
              modules=dict(fresh_data=_m1, resync_eval=_m2, diag_fan_errors=os.path.abspath(dfe.__file__)))
    log(f"fresh: modules {FI['modules']}")
    REF_ACC = None
    if a.expect_json:
        _j = json.load(open(a.expect_json))
        REF_ACC = {c: _j["res"][f"r{a.round}_s{a.seed}"]["cond"][c]["acc"] for c in dfe.CONDS}
    OUT, PR = {}, {}
    for c in dfe.CONDS:   # 1. the checkpoint + evaluation path reproduce the run's own json (all four sets)
        _, acc_c, free_c, pr_c, *_ = evaluate(model, D[c])
        FI["checks"][c] = dict(acc=acc_c, free=free_c, json=None if REF_ACC is None else REF_ACC[c])
        log(f"fresh check {c}: acc {acc_c:.4f} (json {FI['checks'][c]['json']})")
        if REF_ACC is not None:
            _tol = max(0.05, 100 * a.expect_tol_pkts / len(D[c].y))
            FI["checks"][c]["tol"] = _tol
            assert abs(acc_c - REF_ACC[c]) <= _tol, f"{c}: {acc_c} vs json {REF_ACC[c]} (tol {_tol}): wrong checkpoint or path"
        PR[c] = pr_c
    nrep = [fdat.check_replica(r, dd, TX, a.dataset) for r in rx_test for dd in (1, 2, 3, 4)]   # 2. loader replica
    FI["checks"]["replica_units"] = len(nrep)
    FI["checks"]["protocol_packets"] = int(sum(n[0] for n in nrep))
    FI["checks"]["fresh_packets"] = int(sum(n[1] for n in nrep))
    assert FI["checks"]["fresh_packets"] > 0.8 * len(rx_test) * 4 * TX * 100, "fewer fresh packets than expected"
    log(f"fresh: loader replica bit-identical on {len(nrep)} test units; protocol packets {sum(n[0] for n in nrep)}, "
        f"fresh packets {sum(n[1] for n in nrep)} (no repeats)")
    SRC = {"seen_same": (SETS["seen_same"][0], SETS["seen_same"][1], SETS["seen_same"][2], None)}
    for c in ("seen_d34", "CR", "CRD"):   # zero-target-data reference sets (training receivers) + protocol test sets
        SRC[c] = (SETS[c][0], SETS[c][1], SETS[c][2], fdat.cell_index(SETS[c][2], SETS[c][1]))
        assert SRC[c][3].max() < 100
    for c, days in (("CRf", (1, 2)), ("CRDf", (3, 4))):   # 3. fresh sets, same receivers / days / order as CR, CRD
        parts = [(fdat.load_unit(r, dd, 100, 200, TX, a.dataset), r * 10 + dd) for r in rx_test for dd in days]
        SRC[c] = (np.concatenate([p_[0][0] for p_ in parts]), np.concatenate([p_[0][1] for p_ in parts]).astype(np.int64),
                  np.concatenate([np.full(len(p_[0][1]), p_[1]) for p_ in parts]),
                  np.concatenate([p_[0][2] for p_ in parts]))
    for c, (xc, yc, uc, kc) in SRC.items():
        if c in PR:
            pr_c = PR[c]
        else:
            _, _, _, pr_c, *_ = evaluate(model, Data(xc, yc))
        s0 = fdat.snr0(xc)
        xr, info = rse.resync(xc, rse.T_REF, authors_pre)
        ch = np.nonzero(info["cls"] == 1)[0]
        keep = info["cls"] != 1
        assert np.array_equal(xr[keep], xc[keep]), f"{c}: unchanged packets differ after resync"
        _, _, _, pr_rs, *_ = evaluate(model, Data(xr[ch], yc[ch])) if len(ch) else (0, 0, 0, np.zeros((0, TX)), 0)
        fl = s0 < FI["flag_db"]
        okp = pr_c.argmax(1) == yc
        FI["sets"][c] = dict(n=int(len(yc)), flagged=int(fl.sum()), cls=np.bincount(info["cls"], minlength=3).tolist(),
                             shifted_flagged=int((fl & (info["cls"] == 1)).sum()), acc=float(100 * okp.mean()),
                             acc_flagged=float(100 * okp[fl].mean()) if fl.any() else None,
                             acc_unflagged=float(100 * okp[~fl].mean()) if (~fl).any() else None,
                             acc_shifted=float(100 * okp[ch].mean()) if len(ch) else None,
                             acc_shifted_resync=float(100 * (pr_rs.argmax(1) == yc[ch]).mean()) if len(ch) else None)
        log(f"fresh {c}: " + json.dumps(FI["sets"][c]))
        OUT.update({f"{c}_probs": pr_c.astype(np.float32), f"{c}_y": yc.astype(np.int8), f"{c}_unit": uc.astype(np.int16),
                    f"{c}_k": (kc if kc is not None else np.full(len(yc), -1)).astype(np.int16),
                    f"{c}_snr0": s0.astype(np.float32), f"{c}_cls": info["cls"].astype(np.int8),
                    f"{c}_D": info["D"].astype(np.int16), f"{c}_Dest": info["D_est"].astype(np.int16),
                    f"{c}_rs_idx": ch.astype(np.int32),
                    f"{c}_rs_probs": np.asarray(pr_rs, np.float32)})
    np.savez_compressed(a.fresh_out, info=np.array(json.dumps(FI)), **OUT)
    log(f"fresh -> {a.fresh_out}")
    log("DONE")
    sys.exit(0)

if a.stage == "dump":   # v8: teacher logits on the training and validation packets, no training
    def dump_logits(d):
        model.eval()
        dg = torch.tensor(DIG, device="cuda")
        out = []
        with torch.no_grad():
            for i in range(0, len(d), a.eval_bs):
                idx = np.arange(i, min(i + a.eval_bs, len(d)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb, pos, _ = build(model, d, idx)
                    ld, _ = model.answer_logits(emb, pos)
                out.append(ld[:, dg].float().cpu().numpy())
        return np.concatenate(out)
    lt, lv = dump_logits(D_tr), dump_logits(D_SEL)
    np.savez(a.dump_out, logits_tr=lt.astype(np.float32), y_tr=D_tr.y.astype(np.int64), xsum=xsum(x_tr),
             logits_va=lv.astype(np.float32), y_va=D_SEL.y.astype(np.int64), src=np.array(a.init_from),
             kind=np.array(a.input))
    log(f"dump {a.init_from} -> {a.dump_out}: train acc {(lt.argmax(1) == D_tr.y).mean() * 100:.2f} "
        f"val acc {(lv.argmax(1) == D_SEL.y).mean() * 100:.2f} ({len(lt)} / {len(lv)} packets)")
    log("DONE")
    sys.exit(0)

if a.stage == "eval":
    def wise_state(al):
        ft = ck["state"]
        return {k: ((1.0 - al) * BASE[k].float() + al * v.float()) if k in BASE else v for k, v in ft.items()}

    def soup_state(paths):
        sds = [torch.load(q, map_location="cpu", weights_only=False)["state"] for q in paths]
        keys = set(sds[0])
        assert all(set(x) == keys for x in sds), "soup members have different tensors"
        return {k: (sum(x[k].float() for x in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k]
                for k in keys}

    jobs = []
    if a.init_from and a.wise:
        assert all(k in BASE for k in ck["state"] if k.startswith("lm.")), "checkpoint tensor missing from base"
        jobs += [(f"wise{al:g}", dict(kind="wise", alpha=al), lambda al=al: wise_state(al))
                 for al in (float(v) for v in a.wise.split(",") if v.strip())]
    for i, sp in enumerate(a.soup):
        members = [q for q in sp.split(",") if q.strip()]
        jobs.append((f"soup{i}", dict(kind="soup", members=members), lambda m=members: soup_state(m)))
    out = {}
    for name, meta, make in jobs:
        st = make()
        ent = final_eval(st, f"{TAG}_{name}", name)
        out[name] = dict(meta, val_acc=ent["cond"]["seen_same"]["acc"], res=ent)
        del st
    wise = [n for n in out if out[n]["kind"] == "wise"]
    sel = max(wise, key=lambda n: (out[n]["val_acc"], out[n]["alpha"])) if wise else None
    if sel:
        log(f"selected by validation: {sel} (seen_same {out[sel]['val_acc']:.2f})")
    json.dump({"args": vars(a), "prompt": prompt, "init_from": a.init_from, "selected_wise": sel, "variants": out},
              open(os.path.join(a.workdir, f"{TAG}.json"), "w"), indent=1)
    log("DONE")
    sys.exit(0)

def snapshot():   # (v11: defined here too, the route stage uses it before the v8 definition below)
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k not in SKIP}


if a.stage == "route":   # v11: frame-structure-aware dual reading inside ONE model (see the v11 note in the docstring)
    import hashlib  # noqa: E402
    import importlib.util  # noqa: E402
    from utils.load_data import preprocessing as authors_pre  # noqa: E402

    def load_here(name):   # by absolute path: never a same-named copy inside --code
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]
    fdat, _m1 = load_here("fresh_data2")
    rse, _m2 = load_here("resync_eval")
    TON = bool(a.route_time)
    dig_t = torch.tensor(DIG, device="cuda")
    RI = dict(route_db=a.route_db, route_time=a.route_time, route_q=a.route_q, lp_epochs=a.lp_epochs,
              route_epochs=a.route_epochs, route_warmup=a.route_warmup, lr=a.lr, lr_new=a.lr_new, kd=a.kd,
              kd_time=a.kd_time, kd_tau=a.kd_tau, kd_alpha=a.kd_alpha, time_proj_from=a.time_proj_from,
              init_from=a.init_from, T=rse.T_REF, modules=dict(fresh_data=_m1, resync_eval=_m2))

    def chat_segs(content):
        try:
            pr = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        except Exception:   # noqa: BLE001  (the same fallback as the main prompt)
            pr = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        sg = [tok(q, add_special_tokens=False)["input_ids"] for q in pr.split(SIG)]
        assert len(sg) == 2, content
        return sg
    assert len(SEGS) == 2
    TPLS = {"F": SEGS,
            "Tb": chat_segs("Here are the time-domain samples of a received WiFi packet whose preamble is not aligned "
                            f"with the window start: {SIG}\n{ASK}"),
            "Tc": chat_segs(f"Here are the time-domain samples of a received WiFi packet whose window starts with the "
                            f"preamble: {SIG}\n{ASK}")}
    TPL_T = {k: [torch.tensor(q, dtype=torch.long, device="cuda") for q in sg] for k, sg in TPLS.items()}
    RI["prompts"] = {k: tok.decode(sg[0]) + "<SIGNAL>" + tok.decode(sg[1]) for k, sg in TPLS.items()}
    log("route prompts: " + json.dumps(RI["prompts"]))

    if TON:   # the time projector starts as P's (same geometry: Conv1d 2 -> H, kernel 16, stride 8, gain)
        _sp = torch.load(a.time_proj_from, map_location="cpu", weights_only=False)["state"]
        with torch.no_grad():
            model.patch_t.weight.copy_(_sp["patch.weight"].float())
            model.patch_t.bias.copy_(_sp["patch.bias"].float())
            model.gain_t.copy_(_sp["gain"].float().reshape(()))
        del _sp
        log(f"route: time projector copied from {a.time_proj_from}")

    def teacher_table(files):   # the v8 teacher target (mean of softmax(logits / tau)), same checks
        ps = []
        for fn in files.split(","):
            z = np.load(fn, allow_pickle=True)
            assert np.array_equal(z["y_tr"].astype(np.int64), D_tr.y), f"{fn}: training labels differ"
            assert np.allclose(z["xsum"], xsum(x_tr), rtol=1e-6, atol=1e-3), f"{fn}: training packets differ"
            lt = z["logits_tr"].astype(np.float64)
            q = np.exp((lt - lt.max(1, keepdims=True)) / a.kd_tau)
            ps.append(q / q.sum(1, keepdims=True))
        return torch.from_numpy(np.mean(ps, 0).astype(np.float32)).cuda()
    KD_F = KD_T                                        # --kd: targets of the frequency prompts (loaded by the v8 block)
    KD_TM = teacher_table(a.kd_time) if TON else None  # --kd_time: targets of the time prompts

    FL_TR = fdat.snr0(x_tr) < a.route_db
    XT_TR, XF_TR = x_tr.astype(np.float32), D_tr.x
    FL = {c: fdat.snr0(SETS[c][0]) < a.route_db for c in dfe.CONDS}
    RI["flagged"] = {"train": int(FL_TR.sum()), **{c: int(FL[c].sum()) for c in dfe.CONDS}}
    log(f"route: flagged {RI['flagged']} (train {len(FL_TR)})")

    def sub(n):   # evaluation subset (all, or a fixed random draw for smoke tests, as evaluate())
        return np.arange(n) if not a.eval_max or a.eval_max >= n else np.sort(np.random.RandomState(0).permutation(n)[:a.eval_max])

    def emb_tpl(xv, yv, tk):   # call inside autocast (as v8's build)
        y = torch.from_numpy(np.asarray(yv, np.int64)).cuda()
        ans = torch.stack([dig_t[y], torch.full_like(y, EOS)], 1)
        E = model.lm.get_input_embeddings()
        B = len(yv)
        s0, s1 = TPL_T[tk]
        sg = model.sig(torch.from_numpy(np.ascontiguousarray(xv, dtype=np.float32)).cuda(), 0 if tk == "F" else 2)
        e0 = E(s0).unsqueeze(0).expand(B, -1, -1)
        emb = torch.cat([e0, sg.to(e0.dtype), E(s1).unsqueeze(0).expand(B, -1, -1), E(ans)], 1)
        pos = torch.full((B,), len(s0) + sg.shape[1] + len(s1) - 1, device="cuda", dtype=torch.long)
        return emb, pos, y

    @torch.no_grad()
    def probs_tpl(xv, yv, tk, sel):   # digit probabilities of template tk for rows sel of (xv, yv)
        was = model.training
        model.eval()
        out = []
        for i in range(0, len(sel), a.eval_bs):
            b = sel[i:i + a.eval_bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, pos, _ = emb_tpl(xv[b], yv[b], tk)
                ld, _ = model.answer_logits(emb, pos)
            out.append(torch.softmax(ld[:, dig_t].float(), 1).cpu().numpy())
        model.train(was)
        return np.concatenate(out) if out else np.zeros((0, TX), np.float32)

    def chunk_loss(xv, idx, tk, table):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pos, y = emb_tpl(xv, D_tr.y[idx], tk)
            ld, le = model.answer_logits(emb, pos)
        loss = sft_loss(ld, le, y)
        if table is not None:
            kt = table[torch.from_numpy(np.asarray(idx)).cuda()]
            kl = F.kl_div(F.log_softmax(ld[:, dig_t] / a.kd_tau, 1), kt, reduction="batchmean")
            loss = a.kd_alpha * loss + (1 - a.kd_alpha) * a.kd_tau ** 2 * kl
        return loss, int((ld[:, dig_t].argmax(1) == y).sum().item())

    def run_step(opt_, k, warm, chunks):   # one optimiser step over several prompt chunks (mean over all prompts)
        for g_ in opt_.param_groups:
            g_["lr"] = g_["base"] * min(1.0, (k + 1) / warm) if warm else g_["base"]
        opt_.zero_grad(set_to_none=True)
        ntot = sum(len(c_[1]) for c_ in chunks)
        tot, cor = 0.0, 0
        for xv, idx, tk, table in chunks:
            if len(idx) == 0:
                continue
            loss, c_ = chunk_loss(xv, idx, tk, table)
            (loss * len(idx) / ntot).backward()
            tot += loss.item() * len(idx)
            cor += c_
        gn = torch.nn.utils.clip_grad_norm_([q for g_ in opt_.param_groups for q in g_["params"]], a.clip)
        opt_.step()
        return tot, cor, ntot, float(gn)

    VY, VF, VT, VFL = D["seen_same"].y, D["seen_same"].x, SETS["seen_same"][0].astype(np.float32), FL["seen_same"]

    def val_report():
        s_ = sub(len(VY))
        pf = probs_tpl(VF, VY, "F", s_)
        r_ = dict(val_F=100 * float((pf.argmax(1) == VY[s_]).mean()))
        fl_ = np.nonzero(VFL[s_])[0]
        if TON and len(fl_):
            pt = probs_tpl(VT, VY, "Tb", s_[fl_])
            yy = VY[s_][fl_]
            r_.update(val_Tb_flagged=100 * float((pt.argmax(1) == yy).mean()),
                      val_F_flagged=100 * float((pf[fl_].argmax(1) == yy).mean()),
                      val_dual_flagged=100 * float(((np.log(pf[fl_] + 1e-30) + np.log(pt + 1e-30)).argmax(1) == yy).mean()))
        return r_

    hist = []
    v0 = val_report()
    hist.append(dict(phase="start", epoch=0, **v0))
    log(f"route start: {v0}")
    if a.expect_json and not a.eval_max:   # the start model's frequency reading must be the --init_from run's
        _ref = json.load(open(a.expect_json))["res"][f"r{a.round}_s{a.seed}"]["cond"]["seen_same"]["acc"]
        RI["start_check"] = dict(val_F=v0["val_F"], json=_ref)
        assert abs(v0["val_F"] - _ref) <= 0.05, f"start model seen_same {v0['val_F']} vs json {_ref}"
    rr = np.random.RandomState(a.seed + 11)   # route draws; np.random (the phase-2 epoch order) is left to both arms
    TP = [model.patch_t.weight, model.patch_t.bias, model.gain_t]
    _tid = {id(q) for q in TP}
    MP = [q for q in train_params if id(q) not in _tid]
    t_all = time.time()
    if TON and a.lp_epochs:   # phase 1: only the time projector
        for q in model.parameters():
            q.requires_grad_(False)
        for q in TP:
            q.requires_grad_(True)
        opt1 = torch.optim.Adam([{"params": TP, "lr": a.lr_new, "base": a.lr_new}], weight_decay=0.0)
        k1, fl_idx, cl_idx = 0, np.nonzero(FL_TR)[0], np.nonzero(~FL_TR)[0]
        for ep in range(1, a.lp_epochs + 1):
            model.train()
            te = time.time()
            sel = np.concatenate([fl_idx, cl_idx[rr.rand(len(cl_idx)) < a.route_q]])
            sel = sel[rr.permutation(len(sel))]
            agg = [0.0, 0, 0]
            for i in range(0, len(sel), a.bs):
                b = sel[i:i + a.bs]
                bf, bc = b[FL_TR[b]], b[~FL_TR[b]]
                l_, c_, n_, gn = run_step(opt1, k1, 50, [(XT_TR[bf], bf, "Tb", KD_TM), (XT_TR[bc], bc, "Tc", KD_TM)])
                k1 += 1
                agg = [agg[0] + l_, agg[1] + c_, agg[2] + n_]
                if not math.isfinite(l_):
                    raise SystemExit("non-finite loss in phase 1")
                if a.max_steps and k1 >= a.max_steps:
                    break
            h = dict(phase="lp", epoch=ep, train_loss=agg[0] / agg[2], train_acc=100 * agg[1] / agg[2],
                     sec=time.time() - te, steps=k1, **val_report())
            hist.append(h)
            log(f"route lp ep {ep}: " + json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in h.items()}))
            if a.max_steps and k1 >= a.max_steps:
                break
        for q in train_params:
            q.requires_grad_(True)
    opt2 = torch.optim.Adam([{"params": MP, "lr": a.lr, "base": a.lr}, {"params": TP, "lr": a.lr_new, "base": a.lr_new}],
                            weight_decay=0.0)
    k2, ntr_ = 0, len(D_tr)
    for ep in range(1, a.route_epochs + 1):   # phase 2: everything; the last epoch is the result
        model.train()
        te = time.time()
        perm = np.random.permutation(ntr_)
        agg = [0.0, 0, 0]
        for i in range(0, ntr_, a.bs):
            idx = perm[i:i + a.bs]
            ch = [(XF_TR[idx], idx, "F", KD_F)]
            if TON:
                bf, bc = idx[FL_TR[idx]], idx[~FL_TR[idx]]
                bc = bc[rr.rand(len(bc)) < a.route_q]
                ch += [(XT_TR[bf], bf, "Tb", KD_TM), (XT_TR[bc], bc, "Tc", KD_TM)]
            l_, c_, n_, gn = run_step(opt2, k2, a.route_warmup, ch)
            k2 += 1
            agg = [agg[0] + l_, agg[1] + c_, agg[2] + n_]
            if not math.isfinite(l_):
                raise SystemExit("non-finite loss in phase 2")
            if k2 <= 3 or k2 % 100 == 0:
                log(f"  route step {k2} loss {l_ / n_:.4f} prompts {n_} gn {gn:.2f} "
                    f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
            if a.max_steps and k2 >= a.max_steps:
                break
        h = dict(phase="full", epoch=ep, train_loss=agg[0] / agg[2], train_acc=100 * agg[1] / agg[2],
                 sec=time.time() - te, steps=k2, **val_report())
        hist.append(h)
        log(f"route ep {ep}: " + json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in h.items()}))
        if a.max_steps and k2 >= a.max_steps:
            break
    RI["train_sec"] = time.time() - t_all
    final_state = {k_: (v_.to(torch.bfloat16) if v_.is_floating_point() else v_) for k_, v_ in snapshot().items()}
    load_state(final_state)   # evaluate the bf16-rounded weights that are saved (as v8)

    # ---- evaluation of the last epoch: F, T, F on re-synchronised shifted windows; all readings
    def lg(p_):
        return np.log(np.maximum(p_, 1e-30))
    res, V = {}, {}
    for c in dfe.CONDS:
        n = len(D[c].y)
        s_ = sub(n)
        y = D[c].y[s_]
        raw = SETS[c][0][s_]
        uid = SETS[c][2][s_]
        fl = FL[c][s_]
        pf = probs_tpl(D[c].x, D[c].y, "F", s_)
        xr, info = rse.resync(raw, rse.T_REF, authors_pre)
        sh = info["cls"] == 1
        prs = pf.copy()
        if sh.any():
            prs[sh] = probs_tpl(to_freq(xr[sh]), y[sh], "F", np.arange(int(sh.sum())))
        reads = {"F": lg(pf), "F_rs2": np.where(sh[:, None], lg(pf) + lg(prs), lg(pf))}
        pt = None
        if TON:
            pt = np.zeros_like(pf)
            xt = raw.astype(np.float32)
            for tk, m in (("Tb", fl), ("Tc", ~fl)):
                ii = np.nonzero(m)[0]
                if len(ii):
                    pt[ii] = probs_tpl(xt, y, tk, ii)
            reads["T"] = lg(pt)
            reads["dual"] = np.where(fl[:, None], lg(pf) + lg(pt), lg(pf))
            reads["full"] = np.where((fl & sh)[:, None], lg(pf) + lg(prs) + lg(pt),
                                     np.where(fl[:, None], lg(pf) + lg(pt), np.where(sh[:, None], lg(pf) + lg(prs), lg(pf))))
        ok = {k_: v_.argmax(1) == y for k_, v_ in reads.items()}
        res[c] = dict(n=int(n if not a.eval_max else len(s_)), flagged=int(fl.sum()), shifted=int(sh.sum()),
                      acc={k_: 100 * float(v_.mean()) for k_, v_ in ok.items()},
                      acc_flagged={k_: (100 * float(v_[fl].mean()) if fl.any() else None) for k_, v_ in ok.items()},
                      acc_unflagged={k_: (100 * float(v_[~fl].mean()) if (~fl).any() else None) for k_, v_ in ok.items()},
                      overall_main=dfe.by_model(ok["dual" if TON else "F"], uid),
                      units_main=dfe.unit_table(reads["dual" if TON else "F"].argmax(1), y, uid))
        V[c] = dict(F=pf.astype(np.float32), T=(pt.astype(np.float32) if pt is not None else np.zeros((0, TX), np.float32)),
                    F_rs=prs.astype(np.float32), y=y.astype(np.int8), unit=uid.astype(np.int16), flag=fl, cls=info["cls"].astype(np.int8),
                    D=info["D"].astype(np.int16), Dest=info["D_est"].astype(np.int16), main=reads["dual" if TON else "F"])
        log(f"route eval {c}: " + " ".join(f"{k_} {v_:.2f}" for k_, v_ in res[c]["acc"].items())
            + f" | flagged {res[c]['flagged']}: " + " ".join(f"{k_} {v_:.1f}" for k_, v_ in res[c]["acc_flagged"].items() if v_ is not None))
    # v8-format probs (main reading normalised) + all views
    P_, Y_, U_, C_ = [], [], [], []
    for ci, c in enumerate(dfe.CONDS):
        m_ = V[c]["main"]
        p_ = np.exp(m_ - m_.max(1, keepdims=True))
        P_.append((p_ / p_.sum(1, keepdims=True)).astype(np.float16))
        Y_.append(V[c]["y"]), U_.append(V[c]["unit"]), C_.append(np.full(len(m_), ci, np.int8))
    np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), probs=np.concatenate(P_), label=np.concatenate(Y_),
                        unit=np.concatenate(U_), cond=np.concatenate(C_), cond_names=np.array(dfe.CONDS))
    np.savez_compressed(os.path.join(a.workdir, f"views_{TAG}.npz"),
                        **{f"{c}_{k_}": v_ for c in dfe.CONDS for k_, v_ in V[c].items() if k_ != "main"})
    json.dump({"args": vars(a), "route": RI, "history": hist, "res": {f"r{a.round}_s{a.seed}": res}},
              open(os.path.join(a.workdir, f"{TAG}.json"), "w"), indent=1)
    if a.save_weights and not a.max_steps:
        try:   # weights last (the USB disk has dropped before)
            torch.save({"state": final_state, "args": vars(a), "epoch": len(hist) - 1}, wpath_r := os.path.join(a.workdir, "weights", f"{TAG}.pt"))
            log(f"saved {wpath_r} (bf16)")
        except Exception as e:   # noqa: BLE001
            log(f"WARNING: saving weights failed: {e!r}")
    log("DONE")
    sys.exit(0)

opt = torch.optim.Adam(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6) \
    if a.stage == "sft" else None
wpath = os.path.join(a.workdir, "weights", f"{TAG}.pt")
dig_t = torch.tensor(DIG, device="cuda")

# ---------------------------------------------------------------- training
hist, step, stop, bad, best_ep, best_state, nonfinite = [], 0, False, 0, 0, None, False
SEL_LOSS = a.stage == "sft" and a.select == "loss"
best = float("inf") if SEL_LOSS else -1.0
best_loss, loss_ep, loss_state = float("inf"), 0, None   # v5 --select acc: the loss-best state of the same run
ntr = len(D_tr)


def snapshot():
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k not in SKIP}


if a.stage in ("grpo", "sftc"):   # epoch 0 = the loaded SFT model: same-weights start, selectable as the best
    vl0, va0, vf0, *_ = evaluate(model, D_SEL, a.eval_max)
    hist.append(dict(epoch=0, val_loss=vl0, val_acc=va0, val_free=vf0, steps=0))
    best, best_ep, best_state = vf0, 0, snapshot()
    log(f"ep 0 (SFT start) val {vl0:.4f} / {va0:.2f}% (free {vf0:.2f})  * best")
for ep in range(1, a.epochs + 1):
    model.train()
    te = time.time()
    perm = np.random.permutation(ntr)
    agg = dict(loss=0.0, acc=0, n=0, reward=0.0, active=0.0, kl=0.0, nb=0)
    for i in range(0, ntr, a.bs):
        idx = perm[i:i + a.bs]
        if a.stage == "sft" and step < a.warmup:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / a.warmup
        opt.zero_grad(set_to_none=True)
        chunks = np.array_split(idx, max(1, math.ceil(len(idx) / a.micro))) if a.micro else [idx]
        for ch in chunks:
            w = len(ch) / len(idx)
            g = gather(D_tr, ch, aug=bool(a.hb_aug) or bool(a.shift_aug))
            pos, y = g["pos"], g["y"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld, le = model.answer_logits(embed(model, g), pos)
            if a.stage in ("sft", "sftc"):
                loss = sft_loss(ld, le, y)
                if KD_T is not None:   # v8 knowledge distillation on the ten digit logits
                    kt = KD_T[torch.from_numpy(np.asarray(ch)).cuda()]
                    kl = F.kl_div(F.log_softmax(ld[:, dig_t] / a.kd_tau, 1), kt, reduction="batchmean")
                    loss = a.kd_alpha * loss + (1 - a.kd_alpha) * a.kd_tau ** 2 * kl
                agg["acc"] += (ld[:, dig_t].argmax(1) == y).sum().item()
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ld_ref, _ = ref_model.answer_logits(embed(ref_model, g), pos)
                lp = F.log_softmax(ld / a.temp, 1)
                with torch.no_grad():
                    samp = torch.multinomial(lp.exp(), a.group, replacement=True)
                    r = (samp == dig_t[y][:, None]).float()
                    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
                lpr = F.log_softmax(ld_ref.float() / a.temp, 1)
                kl = (lp.exp() * (lp - lpr)).sum(1).mean()
                loss = -(adv * lp.gather(1, samp)).mean() + a.beta * kl
                agg["reward"] += r.mean().item() * len(ch)
                agg["active"] += (r.std(1) > 0).float().sum().item()
                agg["kl"] += kl.item() * len(ch)
                agg["acc"] += (ld[:, dig_t].argmax(1) == y).sum().item()
            (loss * w).backward()
            agg["loss"] += loss.item() * len(ch)
            agg["n"] += len(ch)
        if not math.isfinite(agg["loss"]):   # keep the best state found so far instead of losing the run
            log(f"non-finite loss at step {step + 1}: stopping, best state so far is kept")
            nonfinite = stop = True
            break
        gn = torch.nn.utils.clip_grad_norm_(train_params, a.clip)
        opt.step()
        step += 1
        if step <= 3 or step % 100 == 0:
            log(f"  step {step} loss {agg['loss'] / agg['n']:.4f} {(time.time() - te) / (i // a.bs + 1):.2f} s/step "
                f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"
                + (f" kl {agg['kl'] / agg['n']:.2e}" if a.stage == "grpo" else ""))
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    if nonfinite:
        break
    vl, va, vf, *_ = evaluate(model, D_SEL, a.eval_max)
    lr_now = opt.param_groups[0]["lr"]
    if sched is not None and step >= a.warmup:
        sched.step(vl)
    h = dict(epoch=ep, train_loss=agg["loss"] / agg["n"], train_acc=100 * agg["acc"] / agg["n"], val_loss=vl,
             val_acc=va, val_free=vf, lr=lr_now, sec=time.time() - te, steps=step, grad_norm=float(gn),
             mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if a.stage == "grpo":
        h.update(reward=agg["reward"] / agg["n"], active_groups=100 * agg["active"] / agg["n"], kl=agg["kl"] / agg["n"])
    hist.append(h)
    msg = (f"ep {ep} train {h['train_loss']:.4f} / {h['train_acc']:.2f}%  val {vl:.4f} / {va:.2f}% (free {vf:.2f})  "
           f"lr {lr_now:.2e}  {h['sec']:.0f}s  mem {h['mem_gb']:.1f} GB")
    if a.stage == "grpo":
        msg += f"  reward {h['reward']:.4f} active {h['active_groups']:.1f}% kl {h['kl']:.5f}"
    better = vl < best if SEL_LOSS else vf > best
    if better or best_state is None:
        best, bad, best_ep = (vl if SEL_LOSS else vf), 0, ep
        best_state = snapshot()
        msg += "  * best"
    else:
        bad += 1
    if a.stage == "sft" and a.select == "acc" and vl < best_loss:   # bf16 copy: the final evaluation rounds anyway
        best_loss, loss_ep = vl, ep
        loss_state = {k: (v.to(torch.bfloat16) if (v.is_floating_point() and not a.lora) else v)
                      for k, v in snapshot().items()}
        msg += "  (loss-best)"
    log(msg)
    if stop or bad >= a.patience:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best {best:.4f} at epoch {best_ep}")
        break
else:
    log(f"stop at the epoch cap {a.epochs}, best {best:.4f} at epoch {best_ep}")

if best_state is None:   # non-finite loss before the first validation: nothing valid to evaluate
    log("no valid state (non-finite loss in epoch 1); writing history only")
    json.dump({"args": vars(a), "base": base, "history": hist, "error": "non-finite loss in epoch 1"},
              open(os.path.join(a.workdir, f"{TAG}.json"), "w"), indent=1)
    sys.exit(1)
# the best state is rounded to bf16 BEFORE the final evaluation, so the reported numbers, the saved checkpoint
# (bf16, about 1.7 GB: smaller write bursts on the USB disk) and the GRPO starting point are the same model
if not a.lora:   # LoRA checkpoints stay fp32 (trainable tensors only, ~0.1 GB)
    best_state = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in best_state.items()}


# ---------------------------------------------------------------- evaluation (clean only in this round; final_eval is
# defined above the optimiser since v6)
res_lossbest = None
if loss_state is not None:   # v5 --select acc: the v2-v4 rule (lowest validation loss) on the same run
    res_lossbest = {"epoch": loss_ep, "val_loss": best_loss,
                    "res": final_eval(loss_state, f"{TAG}_lossbest", f"loss-best (epoch {loss_ep})")}
    del loss_state
entry = final_eval(best_state, TAG, f"best (epoch {best_ep}, select {a.select if a.stage == 'sft' else 'acc'})")
json.dump({"args": vars(a), "prompt": prompt, "segments": [len(s) for s in SEGS], "digits": DIG, "eos": EOS,
           "units": dict(units=a.units, rxA=RX_A, rxB=RX_B, n_train=int(len(y_tr)), n_select=int(len(D_SEL))),
           "model": dict(name=MNAME, H=model.H, emb_rms=model.emb_rms, tied=model.tied, params=n_par,
                         trainable=sum(q.numel() for q in train_params), n_lora=model.n_lora),
           "base": base, "history": hist, "best_epoch": best_ep, "res": {f"r{a.round}_s{a.seed}": entry},
           "res_lossbest": res_lossbest, "hb": HB, "kd": KD_INFO,
           "shift_aug": dict(SA, p=a.shift_aug, smin=a.shift_min, smax=a.shift_max)},
          open(os.path.join(a.workdir, f"{TAG}.json"), "w"), indent=1)
try:   # weights last: results are already on disk if this large write fails (the USB disk has dropped twice)
    torch.save({"state": best_state, "args": vars(a), "epoch": best_ep}, wpath)
    log(f"saved best (epoch {best_ep}) to {wpath} (bf16)")
except Exception as e:
    log(f"WARNING: saving weights failed: {e!r}")
log("DONE")
