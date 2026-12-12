"""Experiment 114 (千问实验记录.md, registered 2026-12-10 before code): small_run29.py (652d28d5) plus:
  --efloor F     energy-floored frequency token gate g_j = P_j / (P_j + F) in TinyB and TinyP (0 = off, zero extra params);
  --orb_eval M   evaluation orbit directions: rand (default, RandomState(seed+37)) | oct8 (6 octahedral axes + 2 body diagonals);
  --orbit_sd W   orbit-to-clean self-distillation W * KL(stopgrad(p_avg) || p_copy0) (0 = off); label_smooth also smooths sup;
  --m7v2         evaluate M7' (m7_inv2.py) with counterfactual CFO-stability u(x) and single-pass copy-0 (probs_c0, probs_cfr).
Without the new switches, every code path and tag is small_run29.py's unchanged. small_run29.py's docstring follows.

Experiment 110 (千问实验记录.md, registered 2026-12-10; user "做成模块"): small_run28.py (0dd2fadf) plus --m7: the module M7 of
m7_inv.py (the invariant band-evidence path). After training, M7's band discriminants are fitted in closed form on the
network's training windows (x_tr, y_tr); for every evaluation set the fused decision argmax[log(p_net + 1e-6) + M7 evidence]
is evaluated NEXT TO the network's own. The network, its training and every existing output are unchanged: the json gets
res[..]["cond_m7"] (same layout as "cond") and the npz gets "probs_m7" (softmax of the fused scores). The tag is unchanged.
Without --m7: small_run28.py exactly. small_run28.py's docstring follows.

Experiment 109 (千问实验记录.md, registered 2026-12-09 before running; user "可以"): small_run27.py (d080f67c) plus
--cfob_cov auto | zero (with --cfob): the coverage-matched removal strength of cfob3.py. The window is derotated by
mu_p + lam_rm (w - mu_p), lam_rm = G / (G + sig(s)^2), instead of M6's shrunk CFO; the branch's inputs are unchanged.
  auto: G = tau^2 h(K) (tau = the hierarchical drift fit M6 already uses for its drift prior, K = number of training
        receivers, h = cfob3.h_of_k) when the training data identify the drift; G = D^2 / 3 of the drift box otherwise;
  zero: G = 0, no removal (a diagnostic: M6's branch on the window derotated only by the constant mu_p).
Tag "_cfobc" / "_cfobz" instead of "_cfob". Without --cfob_cov: small_run27.py exactly (cfob3.py with rm_G = None is cfob2.py).
small_run27.py's docstring follows.

Experiment 103 (千问实验记录.md, registered 2026-12-08 before running; user "你先做吧"): small_run26.py plus --cfob_tail eps
(M6t): the CFO branch of cfob2.py with a heavy tail (in training each window's CFO input is, with probability eps, the CFO of
another window of the batch). Tag "_cfobt<100 eps>" instead of "_cfob". eps = 0: small_run26.py's M6 exactly.
small_run26.py's docstring follows.

Experiment 102 (千问实验记录.md, registered 2026-12-08 before running; user "做频偏分支"): small_run25.py plus M6, the
drift-marginalised CFO branch of cfob.py (--cfob; arms T and P):
  the model reads the RAW window; its front end (no parameters, float64) estimates the window's CFO w and lag-20 SNR s,
  shrinks the CFO (w_used = mu_p + lam (w - mu_p), lam = sig_p^2 / (sig_p^2 + sig(s)^2), experiment 96) and derotates the
  window by w_used; the backbone (TinyB, or TinyB + M2) reads the derotated window, as in experiment 96;
  the branch reads u = (w_used - mu_p) / sig_p and lam, averages GELU(L1([u + delta_k / sig_p, lam])) over K = 8 drift copies
  (training: fresh draws from the branch's own generator, seed + 102; evaluation: the 8 quantiles of the drift distribution),
  and a zero-initialised L2 gives a FiLM (t <- t (1 + a) + b) on the backbone's input tokens before the Transformer.
  Calibration from the TRAINING windows only (training receivers x days 1-2 minus the validation split), before the model is
  built: cfo_shrink.calibrate (mu_p, sig_p, sig(s)); drift = N(0, tau^2), tau^2 = tau_rx^2 + median_c tau_c^2 of dmc_h.fit
  on the windows with s >= 3 (>= 4 training units), else U(-D, D), D = 5 ppm x 2.462 GHz.
  The branch is built inside torch.random.fork_rng (seed + 102): the backbone's initial weights and the training random
  stream are those of the run without --cfob. Tag "_cfob".
  Self-checks (registered; stop on failure): front-end w, s vs cfo_shrink.feats <= 1e-6; lam, u <= 1e-9; derotated windows
  vs cfo_shrink.derotate <= 1e-6 (relative); re-estimated CFO after derotation = w - w_used within 0.2 kHz for >= 99 % of
  the windows with s >= 3; at initialisation the output equals the backbone (same RNG state) on the numpy-derotated windows
  (<= 1e-4); FiLM exactly 0 at initialisation; the branch's training draws leave the global RNG untouched; extra parameters
  <= 10 % of arm T.
Without --cfob every code path is small_run25.py's. small_run25.py's docstring follows.

Experiment 84 (千问实验记录.md, pre-registered 2026-12-07 17:02, self-check 2 amended 17:1x; user "做窗内自校准层"):
small_run24.py plus M5, the window self-calibration branch (--wsc; arms T and P):
  period tokens: the first 240 samples cut into 12 periods of 20 (one L-STF period at 25 Msps); 20-point DFT Y_p; template
  T = mean of the 12; u_p = Y_p conj(T) / (|T|^2 + eps^2 mean|T|^2), eps = --wsc_eps (0.05); token = [Re u_p, Im u_p,
  ln(E_p / mean E + 1e-6)] (41 values) -> Linear(41 -> --wsc_d = 32) -> one Gated DeltaNet block (small_run's DeltaBlock,
  --wsc_heads = 2 heads, feed-forward --wsc_ff = 64, no dropout) over the 12 periods in time order -> LayerNorm -> mean ->
  times the window's lag-20 periodicity r20 -> gamma * W (Linear(32 -> 64), no bias; gamma a scalar starting at 0) added to
  the backbone's pooled feature before the head. Arm P (B7): the branch is computed once on the original window and added to
  the mean over the copies and to every copy's feature (the per-copy cross-entropy uses copy feature + branch).
  The branch is built inside torch.random.fork_rng with seed + 84, so the backbone's initial weights and the training random
  stream are those of the run without --wsc. Tag "_wsc".
  Self-checks (registered; stop on failure; none draws torch random numbers): token features and r20 == numpy reference
  (exp84_modules, relative <= 1e-9, float64); every period's spectrum times the same random all-pass response leaves the
  u_p part unchanged (<= 1e-9; amendment 17:1x: for |H| != 1 the eps term makes it approximate, reported only); with
  gamma = 0 the branch output is exactly 0 and the model output finite; extra parameters <= 10 % of arm T.
  Report after training: gamma and |gamma W g| / |h| percentiles on 1024 validation windows.
Without --wsc every code path is small_run24.py's (B0's fold 0 is rerun as the registered guard).
small_run24.py's docstring follows.

Experiment 82 (千问实验记录.md, pre-registered 2026-12-07 15:19; user "先登记频偏漂移轨道，跑起来"): small_run23.py plus M3,
the CFO orbit (exp82_modules.CFOOrbit):
  --arm Q --cfo_sd S   B4 = B0 + M3: TinyB's body on --phs_k = 9 copies, copy 0 unchanged, copies 1..8 multiplied in the time
                       domain by exp(j 2 pi delta (n - 127.5) / 25 MHz), delta ~ N(0, S^2) (training: fresh offsets per window
                       and step from the module's own generator, seed + 43; evaluation: S Phi^-1((i - 0.5) / 8), i = 1..8, the
                       same for every window); features averaged, then the head; --orbit_loss sup adds the mean per-copy
                       cross-entropy, as M2. Tag "smallQ_<ds>_d64_noaug_osup_pk9_cfo<S>_r<r>_s<seed>".
  --arm P --cfo_sd S   B5 = B0 + M2 + M3: copy i is first CFO-shifted (M3), then multiplied by M2's TPh all-pass i (TPh's mean
                       group delay from the unshifted spectrum, as M2); the two draws are independent; evaluation pairs M2's
                       fixed copy i with M3's offset i. Tag "smallP_<ds>_d64_noaug_osup_pk9sr<min>-<max>_cfo<S>_r<r>_s<seed>".
  Self-checks (registered, stop on failure; none draws torch random numbers): parameters equal arm T's; ramp phases == numpy
  (<= 1e-9 rad); time-domain magnitude unchanged (<= 1e-9 relative); copies == numpy (<= 1e-9 relative; added, stricter than
  the phase check); zero offsets (and zero TPh strength for B5) give the one-pass features (<= 1e-4); +10 kHz moves the front
  end's CFO estimate by 10 +- 0.01 kHz for >= 95 % of 256 validation windows; for B5, M2's own three checks run with the CFO
  offsets set to 0.
Without arm Q and --cfo_sd every code path is small_run23.py's (B0's fold 0 is rerun as the registered guard).
small_run23.py's docstring follows.

Experiment 80 amendment (千问实验记录.md, 2026-12-05 19:33; user "M1 只做幅度，按这个改登记重跑"): small_run22.py plus
  --lsc_amp  M1a, the amplitude-only M1 (exp80_modules2.LSCAmp): fit bins = all candidate bins |k| <= 83; fixed weights = mean
             training power per bin (at most 20000 evenly spaced training windows of this run), normalised to mean 1; ln|Z|
             fitted with Legendre P0..P4 of v = k / 83 by weighted least squares; Z' = Z / exp(fit) at every bin (v clipped);
             the phase is not touched. Arms T and P (B1 = arm T + --lsc_amp, B3 = arm P + --lsc_amp). Tag "_lsca".
  Self-checks (registered, stop on failure): torch == numpy (<= 1e-6 relative) for >= 99 % of 256 validation windows; 167 fit
  bins with finite weights; after multiplying by exp(0.1 P1 - 0.08 P2 + 0.05 P3) the output of >= 99 % of the windows is
  unchanged (<= 1e-6 relative); phase unchanged (<= 1e-9 rad); M1a applied again: median of the largest |P1..P4| coefficient
  <= 1e-6. exp80_modules2.py = exp80_modules.py plus M1a (nothing else changed).
All other behaviour: small_run22.py's code, unchanged. small_run22.py's docstring follows.

Experiment 80 (pre-registered in 千问实验记录.md, 2026-12-05 19:01; user "Register steps 1 and 2"): two modules on TinyB.
  --lsc     M1, low-order response canonicalisation (exp80_modules.LSC) on the 256-bin spectrum (fftshift order, / 16) before
            the patch layer (arms T and P): candidate bins |k| <= 83, template from at most 20000 evenly spaced training windows
            of this run's training receivers, N = 256, kmax = 83; no trainable parameters. Tag "_lsc".
  --arm P   M2, phase orbit (exp80_modules.PhaseOrbit): TinyB's body on --phs_k = 9 copies of the (canonicalised) spectrum,
            copy 0 unchanged, copies 1..8 TPh all-passes with |s| uniform integer in [--phs_min, --phs_max], domain = all 256
            bins; features averaged, then the head; --orbit_loss sup adds the mean per-copy cross-entropy (weight
            --orbit_lambda), as OPS. Training copies: the module's own generator (seed + 31); evaluation copies: RandomState(seed
            + 37), the same for every window. Tag "smallP_<ds>_d64_noaug_osup_pk9sr<min>-<max>[_lsc]_r<r>_s<seed>".
  Self-checks (registered): parameters equal arm T's; M1 torch == numpy reference (<= 1e-6 relative) for >= 99 % of 256
  validation windows (a near-tie on the timing grid may pick another point); >= 100 fit bins; a known phase + timing response leaves the output of >= 95 % of those windows unchanged
  (<= 1e-6 relative); median of the largest low-order coefficient (P1..P4) fitted again after M1 <= 0.05; M2 phases == numpy
  reference (<= 1e-9 rad) and the magnitude unchanged (<= 1e-6 relative, float32 copies); with |s| = 0 the orbit output equals one body pass
  (<= 1e-4; float32, batches of different size). None of them draws torch random numbers.
All other behaviour: small_run21.py's code, unchanged. small_run21.py's docstring follows.

Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"):
  --inner k/K   the training receivers of --round are cut into K contiguous blocks; block k is held out. Training uses the
                other blocks; the sets CR / CRD become the held-out training receivers (days 1-2 / 3-4); the outer test
                receivers of the round are never used (asserted). Tag gets "_in<k>of<K>".
All other behaviour: small_run20.py's code, unchanged. small_run20.py's docstring follows.

Experiment 77 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
  --awgn lo,hi  Shen et al.'s AWGN on every training window (SNR ~ U(lo, hi) dB of the window's power, own RNG
                RandomState(seed + 11)), unit power restored; validation and test windows clean. Tag "_awgn<lo>-<hi>".
  --arm C       channel-independent spectrogram input (Shen et al.'s CIS: boxcar frames of --cis_win = 16 samples, hop 8,
                log10 ratio of adjacent frame powers -> 30 tokens of 16 values), TinyB's Transformer body (model TinyC).
  Self-checks (registered): the CIS is unchanged by a complex gain of the window (<= 1e-3); AWGN drawn at 10 dB has a
  measured SNR within 0.5 dB of 10.
All other behaviour: small_run19.py's code, unchanged. small_run19.py's docstring follows.

Experiment 73 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
  --shift_mode phs: with probability --shift_aug, the spectrum gets a random smooth all-pass exp(-j A f(u)) (f = Gaussian
                    weights on Legendre P2..P4 of u = 2 k / N, mean removed, unit RMS; A = 0.46832 |s| rad = the RMS of the
                    quad phase at the same |s|, |s| uniform integer in [--shift_min, --shift_max]); the energy-weighted mean
                    group delay is removed with a linear phase, so the window does not move.
  --shift_mode mag: with probability --shift_aug, the spectrum is multiplied by a random smooth gain 10^(--mag_db h(u) / 20)
                    (h = Gaussian weights on P1..P4, mean removed, unit RMS): only the magnitude changes, never the phase.
  Power is restored afterwards as in every mode. TAG gets "_mag<db>" for --shift_mode mag.
  Self-checks (registered): phs with |s| = 20 on 64 windows: |energy-weighted mean group delay| <= 1 sample for >= 90 %,
  the group-delay formula within 0.5 sample of the numerical one, magnitude unchanged (<= 1e-9 relative); mag: phase
  unchanged (<= 1e-9 rad), RMS gain ripple = --mag_db (<= 1e-6 dB).
All other behaviour: small_run18.py's code, unchanged. small_run18.py's docstring follows.

Experiment 68 (pre-registered in 千问实验记录.md, 2026-12-04; user "一直帮我找机制跑验证，直到有效为止"):
  --shift_mode quad: with probability --shift_aug, the window's spectrum is multiplied by exp(-j 2 pi s (k - kc)^2 / N^2)
                     (k signed bin, N = 256, kc = the window's spectral energy centroid, so the mean group delay is 0), s = +-uniform integer in [--shift_min, --shift_max]: zero-mean dispersion,
                     group delay 2 s k / N samples (+-s at the band edges, 0 at the centre); the window as a whole does not
                     move. Same random draws as the other shift modes. Self-check (registered, amended before launch): with s = 20 the energy-weighted mean
                     group delay sum |Z_k|^2 2 s k / N / sum |Z_k|^2 is within +-1 sample for >= 90 % of 64 windows
                     (the cross-correlation peak lag is logged only: a periodic L-STF moves it without moving the window).
  TAG gets "_sr<min>-<max>" when the shift range is not the default [3, 20].
All other behaviour: small_run16.py's code, unchanged. small_run16.py's docstring follows.

Experiment 66 (pre-registered in 千问实验记录.md, 2026-12-04 18:25; user "登记检验实验", "写代码并排队"):
  --orbit_weight feat | mix (arm O): posterior-weighted orbit. A score layer a_s = w . h_s + b (64 + 1 parameters,
                   zero-initialised, created without drawing random numbers) gives w = softmax_s(a_s) over the branches.
                   feat (OPW): h = sum_s w_s h_s, then the head (with zero scores identical to the uniform mean).
                   mix (OPM / OPMS): p(y|x) = sum_s w_s softmax(head(h_s)); the model returns log p as its logits, so
                   log_softmax leaves it unchanged and the cross-entropy is the marginal likelihood. With
                   --orbit_loss sup the per-branch logits are the same head(h_s) used in the mixture.
                   The weights of every evaluated window are saved in probs_<tag>.npz (orbit_w, float16). Tag "_w<mode>".
All other behaviour: small_run15.py's code, unchanged. small_run15.py's docstring follows.

Experiment 63 (pre-registered in 千问实验记录.md, 2026-12-04 14:21; user "登记并跑"):
  --eval_from PATH ({r} = fold, {seed} = seed): no training; the weights of an earlier run are loaded and evaluated as
                   usual (sets, probs, zero-padded shifts); for arm O the orbit set of THIS call is used (e.g.
                   --orbit_max 0 = only the unshifted branch). The tag gets "_ev".
  --label_smooth   now acts in every arm (before: arm O only); TAR = TA + --wd 1e-4 --label_smooth 0.1.
All other behaviour: small_run14.py's code, unchanged. small_run14.py's docstring follows.

Experiment 62 (pre-registered in 千问实验记录.md, 2026-12-04 11:07; user "那怎么增强正则", "登记并排队"): regularisers
inside arm O (orbit pooling), no data augmentation:
  --orbit_loss sup  (OPS): + orbit_lambda x mean over branches of the cross-entropy of head(h_s) (same head);
  --orbit_loss cons (OPC): + orbit_lambda x mean over branches of KL(p_avg || p_s), p_avg without gradient;
  --orbit_drop K    (OPD): in training each sample averages a random subset of K branches (generator seeded seed + 29);
                           in evaluation all branches;
  --wd, --label_smooth (OPR, diagnostic): Adam weight decay and label smoothing.
Set-up check at start-up (registered): OPD rows hold exactly K branches with weights summing to 1 (RNG forked, so the
training streams are untouched). A non-finite loss stops the run (as before).
All other behaviour: small_run13.py's code, unchanged. small_run13.py's docstring follows.

Experiment 61 (pre-registered in 千问实验记录.md, 2026-12-04 10:47; user "你去接着跑", "启动吧"): arm O = TinyO =
orbit pooling over circular time shifts, written into the forward pass (no augmentation): for every s in
S = {-orbit_max, -orbit_max + orbit_step, ..., orbit_max}, Z_s[k] = Z[k] e^{-j 2 pi k s / N} (= the window circularly
shifted by s), h_s = TinyB's body (same weights) on Z_s, h = mean_s h_s, logits = head(h). Same computation in training
and test; 204,811 parameters (= arm T). Self-check at start-up (registered): h(x) equals the mean over s of the body
features of the truly rolled windows (float64, <= 1e-6); parameters 204,811.
  OP41 = --arm O --orbit_max 20 --orbit_step 1 --shift_aug 0 --warmup 200;  OP9 = --orbit_step 5
All other arms: small_run12.py's code, unchanged. small_run12.py's docstring follows.

Experiment 60 (pre-registered in 千问实验记录.md, 2026-12-04 10:11; user "你去接着跑"): arm S = TinyS = TinyB (arm T's
model, unchanged, same initial weights) reading a phase-referenced spectrum Y instead of Z = fftshift(fft(z)) / 16:
  --ref lin (RL): R[k] = sum_m v[m] Z[k + m - K//2] (K = --ref_taps = 5 learned complex taps, zero-padded in k; initial
                  value: uniform over the neighbours, centre 0), Y[k] = Z[k] conj(R[k]) / |R[k]|.
                  Exactly invariant to the carrier phase; approximately to time shifts.
  --ref sym (RX): Q[k] = sum_{m=1..K//2} w[m] Z[k+m] Z[k-m] (learned complex weights, circular in k),
                  Y[k] = Z[k]^2 conj(Q[k]) / (|Z[k]| |Q[k]|). Exactly invariant to the carrier phase and circular shifts.
  --ref mag (RM): Y[k] = |Z[k]|.
Self-checks at start-up (registered): parameters (204,821 / 204,815 / 204,811 on ManyRx), carrier phase 1 rad -> logits
(float64, <= 1e-6), circular shifts 7 / -13 / 100 -> logits (<= 1e-6 for sym and mag; lin: report only), Y vs numpy
(<= 1e-4). Augmentation diagnostics for arm T: --shift_mode circ (circular shift) | trunc (no shift, one end zeroed);
zero = the zero-padded shift of all earlier experiments (default, unchanged).
  RL / RX / RM = --arm S --ref lin | sym | mag --shift_aug 0 --warmup 200
  TAc / TAt    = --arm T --shift_aug 0.5 --shift_mode circ | trunc --warmup 200
All other arms: small_run9.py's code, unchanged. small_run9.py's docstring follows.

Experiment 59 (pre-registered in 千问实验记录.md, 2026-12-04 01:16; user "继续跑你说的"): arm K with --canon acorr =
TinyK whose timing score is the fixed Schmidl-Cox-type metric
  s[n] = |sum_{m<L} z[n+m] z*[n+m+L]| / sqrt(sum_{m<L} |z[n+m]|^2 * sum_{m<L} |z[n+m+L]|^2), circular indices,
L = --canon_lag (20 = L-STF period at 25 Msps), window = L; no learned score parameters (204,811 parameters).
Registered pre-check at start-up (arm K, acorr): on the first 2000 validation windows, aligned (cls 0, snr0 >= 10) and
late (cls 1, D > 0, snr0 >= 10) windows: corr(tau, D) >= 0.8 and slope in [0.8, 1.25], tau centred on the circular mean
over aligned windows. TKP = --arm K --canon acorr --shift_aug 0 --warmup 200; TKPA = the same with --shift_aug 0.5.
All other arms: small_run8.py's code, unchanged. small_run8.py's docstring follows.

Experiment 58 (pre-registered in 千问实验记录.md, 2026-12-04 00:39, supplement 00:43; user "先写登记", "开始写代码"):
arm K = TinyK = a learned timing canonicaliser in front of TinyB (arm T's model, unchanged).
  canonicaliser: 8 complex filters of length 33, circular cross-correlation with the complex window z, log(1 + |.|^2),
                 a learned weighted sum over the 8 outputs -> score s[n]; tau = N / (2 pi) * arg(sum_n s[n] e^{j 2 pi n / N}).
                 --canon fixed: s[n] = |z[n]|^2 (no parameters).
  spectrum     : Z_c[k] = fftshift(fft(z))[k] / 16 * e^{j 2 pi k tau / N}, k = -N/2 .. N/2 - 1, then TinyB's body.
  A circular shift by s moves the scores by s, so tau -> tau + s and Z_c is unchanged: the whole model is exactly
  invariant to circular shifts (any weights); a carrier phase leaves tau unchanged. Zero-padded shifts: approximate.
  Self-checks at start-up (registered): parameters (205,347; fixed 204,811), circular invariance of logits and tau
  (float64, s = 7, -13, 100, <= 1e-6), phase invariance of tau (<= 1e-6), canonical spectrum vs numpy (<= 1e-4).
  The body is built first from the same RNG state as arm T, so TK's body starts from T0's / TA's initial weights.
  tau and |v| of every evaluated window are saved in probs_<tag>.npz.
  TK = --arm K --shift_aug 0 --warmup 200; TKA = --arm K --shift_aug 0.5 --warmup 200; TKF = TK with --canon fixed.
All other arms: small_run7.py's code, unchanged. small_run7.py's docstring follows.

Experiment 57 (pre-registered in 千问实验记录.md, 2026-12-04 ~00:17; user: "把平移增强的效果融入到网络架构中去",
"先跑"): arm E = TinyE, a Transformer whose structure is (up to window edges) invariant to time shifts.
  tokens : Conv1d(2 -> d, kernel --tok_kernel (32), stride 1, no padding) on the raw IQ window -> 225 tokens, one per
           sample position; LayerNorm without affine x learnable gain (as TinyB). No absolute position embedding.
  trunk  : --layers pre-norm Transformer layers (d 64, 4 heads, FF 256, GELU, dropout 0.1, as TinyB); position enters
           only through a learned attention bias per head and relative offset (2 * 225 - 1 = 449 values per head).
  readout: LayerNorm -> mean over tokens -> dropout -> Linear (as TinyB).
  A zero-padded shift by s samples moves the tokens by s positions (tokens[s:] of the shifted window = tokens[:-s] of
  the original); the relative bias and the mean do not see a common move. Self-check at start-up (registered): this
  token equality for s = 7 (float64, <= 1e-5) and the parameter count (212,059 for ManyRx).
  TE  = --arm E --shift_aug 0 --warmup 200      TEA = --arm E --shift_aug 0.5 --warmup 200
All other arms: small_run6.py's code, unchanged. small_run6.py's docstring follows.

Experiment 55, part B (pre-registered in 千问实验记录.md, 2026-12-03 ~23:28; user "写登记", "开始写代码"): sub-band
reliability on top of TA (arm T + shift augmentation).
small_run5.py (experiment 54, md5 5bc9298b) plus two switches; with both off the computation is small_run5.py's.
  --rel_embed (TR, model): class TinyBR = arm T plus a reliability input. For token i, e_i = 10 log10(mean power of its
    16 bins / the largest of the 31 tokens), clipped to [-40, 0] dB, / 10; Linear(1, 32) - GELU - Linear(32, d), last
    layer zero-initialised and created after all of arm T's modules, is added to the normalised tokens (where the
    positions are added). 2176 extra parameters; at initialisation the output equals arm T's.
  --band_drop p (TS, training): each training window with probability p gets 1..--bd_nmax random sub-bands (width
    --bd_wmin..--bd_wmax MHz, centre uniform in +-8.3 MHz, attenuation --bd_amin..--bd_amax dB) attenuated and filled
    with complex Gaussian noise at the window's floor (mean power of the far out-of-band bins |k| >= 102), then
    renormalised to unit mean power. Generic random bands, not the B210 pattern. After the shift augmentation, on the
    GPU, own generator (seed + 17). Untouched windows stay bit-identical.
TAG gets _re / _bd<10 p>.
--- small_run5.py's docstring:
Experiment 54 (pre-registered in 千问实验记录.md, 2026-12-03 ~22:25; user "写登记", "开始写代码"): two training changes
of TA (arm T + shift augmentation) aimed at the windows without an L-STF.
small_run4.py (experiment 50, md5 84b25921) plus two switches; with both off the computation is small_run4.py's
(the loaders carry a third tensor, the window state, which does not change the shuffling; the model call is split into
embedding and logits without changing them).
  window states of the training / validation windows: the B files' code, resync_eval.estimate (T_REF) and
    fresh_data2.snr0, state = 0 aligned, 1 late, 2 truncated, 3 weak (snr0 < 10), 4 no L-STF (as the evaluations);
    the validation states are saved (states_<TAG>.npz) and must equal the B files' seen_same_cls / snr0.
  --state_weight x (TW): per-window loss weight p_s^-x (p_s = share of state s in the fold's training set), normalised
    to mean 1 over the training set; model selection on the same weighted validation loss.
  --proto lam (TP): L2-normalised embeddings; class prototypes = EMA (--proto_mom) of the batch's aligned windows (no
    gradient); from epoch 2, lam x cross-entropy of cosine / --proto_tau to the prototypes, for weak and no-L-STF
    windows only; model selection unchanged.
TAG gets _sw<10x> / _pp<10 lam>.
--- small_run4.py's docstring:
Experiment 50 (M2; pre-registered in 千问实验记录.md, 2026-12-03, amended the same day to seed 2023 only; user
"先判再登记", "不用跑那么多种子，你先把方法选好"): tiny-B base plus a delta-rule memory module.
small_run3.py (experiment 48, md5 0261585d) plus arms D and F; arms B / A / R / T are small_run3.py's exactly.
  arm D: arm T with its --layers encoder layers replaced by --n_delta delta-rule memory blocks followed by
         (--layers - --n_delta) of arm T's Transformer layers (default 3 + 1, Qwen3.5's 3:1 pattern). Delta-rule block
         (pre-norm, residual): Qwen3.5's Gated DeltaNet (transformers modeling_qwen3_5.py, Qwen3_5GatedDeltaNet with
         torch_recurrent_gated_delta_rule, use_qk_l2norm_in_kernel=True): in_proj_qkv (no bias) -> causal depthwise
         conv (kernel 4, no bias) -> SiLU -> q, k, v (--heads heads of d / heads); q, k L2-normalised, q / sqrt(dk);
         alpha = exp(-exp(A_log) softplus(in_proj_a x + dt_bias)), beta = sigmoid(in_proj_b x); state from 0, tokens
         from low to high frequency: S <- alpha S; S <- S + beta k (v - S^T k)^T; o = S^T q; gated RMSNorm (weight 1,
         eps 1e-6) times SiLU(in_proj_z x); out_proj (no bias); then arm T's feed-forward sub-layer. Initialisation
         as the source: dt_bias = 1, A_log = log U(0.01, 16).
  arm F: arm T's Transformer on NB's input (small_run's arm B features, CFO removed, 3 x 168): Conv1d(3, d, 8,
         stride 4) = 41 tokens, the rest as arm T; the CFO estimate (NB's scalar) is concatenated before the head.
Self-checks added: delta rule (torch, float32) vs a numpy float64 matrix-form reference on random inputs
(max |diff| <= 1e-4); alpha, beta inside (0, 1) on real tokens; arm D's parameter count <= 1.10 x arm T's.
--- small_run3.py's docstring:
Experiment 48 (pre-registered in 千问实验记录.md, 2026-12-03; user "要，先写登记"): diagnosis of why the 0.8B
spectral reader B led on cross-day and why the small model loses on aligned windows.
small_run2.py (experiment 47, md5 167fc6f0) plus: arm T (tiny B), --warmup, and the shift augmentation in the file
name (saug / noaug). Arms B / A / R are small_run2.py's exactly; with --shift_aug 0 arm B is experiment 46's NB
without the augmentation (NB0).
  arm T: B's spectral input without the 0.8B decoder: no CFO removal, fftshift(fft(z)) / 16 (same power), re / im as
         2 channels, Conv1d(2, d, 16, stride 8) = 31 frequency tokens, LayerNorm (no affine) x learnable gain +
         learnable positions; --layers bidirectional pre-norm Transformer encoder layers (d --d_model, --heads heads,
         feed-forward --ff, GELU, dropout); final LayerNorm, mean over tokens, Linear -> classes.
         Registered training: no shift augmentation, lr 1e-3 with a linear warm-up over --warmup (200) steps.
Self-checks: small_run2.py's, plus arm T's spectral input vs numpy (max |diff| <= 1e-4).
TAG = small<ARM>_<DATASET>_<w48 | d64>_<saug | noaug>_r<round>_s<seed>.
usage (in R, PYTHONPATH=$R/baselines/_shims): python small_run3.py --code IBRFF_DIR --workdir DIR --arm T --round 0 \
    --shift_aug 0 --warmup 200
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--arm", required=True, choices=["B", "A", "R", "T", "D", "F", "E", "K", "S", "O", "C", "P", "Q"])
p.add_argument("--awgn", default="", help="experiment 77: lo,hi SNR range (dB) of AWGN on every training window")
p.add_argument("--cis_win", type=int, default=16, help="experiment 77, arm C: CIS frame length (samples)")
p.add_argument("--inner", default="", help="experiment 78: k/K inner split of the training receivers")
p.add_argument("--lsc", action="store_true", help="experiment 80: M1, low-order response canonicalisation")
p.add_argument("--lsc_amp", action="store_true", help="experiment 80 amendment 19:33: M1a, amplitude-only M1")
p.add_argument("--phs_min", type=int, default=3, help="experiment 80 arm P: smallest |s| of the orbit copies")
p.add_argument("--phs_max", type=int, default=20, help="experiment 80 arm P: largest |s| of the orbit copies")
p.add_argument("--phs_k", type=int, default=9, help="experiment 80 arm P: copies, the unchanged one included")
p.add_argument("--cfo_sd", type=float, default=0.0, help="experiment 82: M3, sd (Hz) of the CFO orbit (arms Q and P; 0 = off)")
p.add_argument("--wsc", action="store_true", help="experiment 84: M5, window self-calibration branch (arms T and P)")
p.add_argument("--wsc_d", type=int, default=32)
p.add_argument("--wsc_heads", type=int, default=2)
p.add_argument("--wsc_ff", type=int, default=64)
p.add_argument("--wsc_eps", type=float, default=0.05)
p.add_argument("--cfob", action="store_true", help="experiment 102: M6, front-end shrinkage CFO removal + drift-marginalised CFO FiLM (arms T and P)")
p.add_argument("--cfob_tail", type=float, default=0.0, help="experiment 103: heavy tail of the CFO branch (probability eps)")
p.add_argument("--cfob_cov", default="", choices=["", "auto", "zero"], help="experiment 109: coverage-matched CFO removal (with --cfob)")
p.add_argument("--m7", action="store_true", help="experiment 110: also evaluate the network + M7 (m7_inv.py)")
p.add_argument("--efloor", type=float, default=0.0, help="experiment 114: energy-floored token gate alpha (0 = off)")
p.add_argument("--orb_eval", default="rand", choices=["rand", "oct8"], help="experiment 114: deterministic oct8 evaluation orbit")
p.add_argument("--orbit_sd", type=float, default=0.0, help="experiment 114: KL(stopgrad(p_avg) || p_copy0) weight")
p.add_argument("--m7v2", action="store_true", help="experiment 114: evaluate M7' (m7_inv2.py) + counterfactual stability u(x)")
p.add_argument("--orbit_max", type=int, default=20, help="arm O: largest circular shift in the orbit set")
p.add_argument("--orbit_step", type=int, default=1, help="arm O: spacing of the orbit set")
p.add_argument("--orbit_loss", default="none", choices=["none", "sup", "cons"], help="arm O: orbit regulariser")
p.add_argument("--orbit_lambda", type=float, default=1.0)
p.add_argument("--orbit_drop", type=int, default=0, help="arm O: branches averaged per sample in training (0 = all)")
p.add_argument("--wd", type=float, default=0.0, help="Adam weight decay")
p.add_argument("--label_smooth", type=float, default=0.0)
p.add_argument("--eval_from", default="", help="experiment 63: evaluate these weights ({r}, {seed}) without training")
p.add_argument("--orbit_weight", default="none", choices=["none", "feat", "mix"], help="experiment 66: posterior-weighted orbit")
p.add_argument("--ref", default="lin", choices=["lin", "sym", "mag"], help="arm S: spectral self-reference")
p.add_argument("--ref_taps", type=int, default=5, help="arm S: K (lin: K taps; sym: lags 1..K//2)")
p.add_argument("--shift_mode", default="zero", choices=["zero", "circ", "trunc", "quad", "phs", "mag"], help="kind of --shift_aug")
p.add_argument("--mag_db", type=float, default=3.0, help="experiment 73, --shift_mode mag: RMS gain ripple (dB)")
p.add_argument("--tok_kernel", type=int, default=32, help="arm E: length of the stride-1 token filters")
p.add_argument("--canon", default="learned", choices=["learned", "fixed", "acorr"], help="arm K: timing score")
p.add_argument("--canon_lag", type=int, default=20, help="arm K, --canon acorr: preamble repetition period (samples)")
p.add_argument("--n_delta", type=int, default=3, help="arm D: delta-rule blocks before the Transformer layers")
p.add_argument("--state_weight", type=float, default=0.0, help="TW: loss weight per window state ~ p_s^-x (0 = off)")
p.add_argument("--proto", type=float, default=0.0, help="TP: weight of the prototype loss (0 = off)")
p.add_argument("--proto_tau", type=float, default=0.1)
p.add_argument("--proto_mom", type=float, default=0.9)
p.add_argument("--rel_embed", action="store_true", help="TR: reliability input (relative token energy)")
p.add_argument("--band_drop", type=float, default=0.0, help="TS: probability of random sub-band suppression (0 = off)")
p.add_argument("--bd_nmax", type=int, default=3)
p.add_argument("--bd_wmin", type=float, default=1.0, help="MHz")
p.add_argument("--bd_wmax", type=float, default=3.5, help="MHz")
p.add_argument("--bd_amin", type=float, default=15.0, help="dB")
p.add_argument("--bd_amax", type=float, default=30.0, help="dB")
p.add_argument("--warmup", type=int, default=0, help="linear learning-rate warm-up steps (0 = none)")
p.add_argument("--d_model", type=int, default=64)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--ff", type=int, default=256)
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"])
p.add_argument("--lam", type=float, default=1.0, help="arm R: weight of the symmetric KL consistency term")
p.add_argument("--pert_db", type=float, default=3.0)
p.add_argument("--pert_rad", type=float, default=1.0)
p.add_argument("--pert_k", type=int, default=6)
p.add_argument("--round", type=int, default=0)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--width", type=int, default=48)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--shift_aug", type=float, default=0.5)
p.add_argument("--shift_min", type=int, default=3)
p.add_argument("--shift_max", type=int, default=20)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop training after this many steps")
p.add_argument("--eval_bs", type=int, default=1024)
p.add_argument("--selfcheck_only", action="store_true")
a = p.parse_args()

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

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # qwen_run_v5.py: diag_fan_errors' tables for the 12 ManySig receivers (authors' order)
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
AWGN_TAG = (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "") + (("_in" + a.inner.replace("/", "of")) if a.inner else "")
TAG = (f"small{a.arm}_{a.dataset}_{f'd{a.d_model}' if a.arm in ('T', 'D', 'F', 'E', 'K', 'S', 'O', 'C', 'P', 'Q') else f'w{a.width}'}_{'saug' if a.shift_aug else 'noaug'}{f'_sw{round(a.state_weight * 10):02d}' if a.state_weight else ''}{f'_pp{round(a.proto * 10):02d}' if a.proto else ''}{'_re' if a.rel_embed else ''}{f'_bd{round(a.band_drop * 10):02d}' if a.band_drop else ''}{f'_k{a.tok_kernel}' if (a.arm == 'E' and a.tok_kernel != 32) else ''}{'_cf' if (a.arm == 'K' and a.canon == 'fixed') else ''}{'_ac' if (a.arm == 'K' and a.canon == 'acorr') else ''}{f'L{a.canon_lag}' if (a.arm == 'K' and a.canon == 'acorr' and a.canon_lag != 20) else ''}{f'_{a.ref}' if a.arm == 'S' else ''}{f'K{a.ref_taps}' if (a.arm == 'S' and a.ref_taps != 5) else ''}{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}{f'{a.mag_db:g}' if a.shift_mode == 'mag' else ''}{f'_sr{a.shift_min}-{a.shift_max}' if (a.shift_aug and (a.shift_min, a.shift_max) != (3, 20)) else ''}{f'_m{a.orbit_max}s{a.orbit_step}' if a.arm == 'O' else ''}{f'_o{a.orbit_loss}' if (a.arm in ('O', 'P', 'Q') and a.orbit_loss != 'none') else ''}{f'_d{a.orbit_drop}' if (a.arm == 'O' and a.orbit_drop) else ''}{f'_w{a.orbit_weight}' if (a.arm == 'O' and a.orbit_weight != 'none') else ''}{AWGN_TAG}{f'_cw{a.cis_win}' if (a.arm == 'C' and a.cis_win != 16) else ''}{'_reg' if (a.wd or a.label_smooth) else ''}{'_ev' if a.eval_from else ''}_r{a.round}_s{a.seed}")
if a.arm == "P" or a.lsc or a.lsc_amp:   # experiment 80: tag parts before _r<round>_s<seed>
    assert a.arm in ("T", "P"), "experiment 80 switches are for arms T and P"
    assert not a.shift_aug and not a.awgn and not a.inner and (not a.eval_from or a.m7v2), "experiment 80 runs without augmentation"
    assert not (a.lsc and a.lsc_amp), "--lsc and --lsc_amp together: not defined"
    _p80 = (f"_pk{a.phs_k}sr{a.phs_min}-{a.phs_max}" if a.arm == "P" else "") + ("_lsc" if a.lsc else "") + ("_lsca" if a.lsc_amp else "")
    _tail = f"_r{a.round}_s{a.seed}"
    assert TAG.endswith(_tail)
    TAG = TAG[:-len(_tail)] + _p80 + _tail
if a.arm == "Q" or a.cfo_sd:   # experiment 82: tag parts before _r<round>_s<seed>
    assert a.arm in ("P", "Q") and a.cfo_sd > 0, "experiment 82: --cfo_sd > 0 with arm P or Q"
    assert not a.shift_aug and not a.awgn and not a.inner and not a.eval_from and not a.lsc and not a.lsc_amp, \
        "experiment 82 runs without augmentation and without M1"
    _tail = f"_r{a.round}_s{a.seed}"
    assert TAG.endswith(_tail)
    TAG = TAG[:-len(_tail)] + (f"_pk{a.phs_k}" if a.arm == "Q" else "") + f"_cfo{round(a.cfo_sd)}" + _tail
if a.wsc:   # experiment 84: tag part before _r<round>_s<seed>
    assert a.arm in ("T", "P"), "--wsc is for arms T and P"
    assert not (a.lsc or a.lsc_amp or a.cfo_sd or a.shift_aug or a.awgn or a.inner or a.eval_from or a.rel_embed), \
        "experiment 84 runs without augmentation, M1 or M3"
    _tail = f"_r{a.round}_s{a.seed}"
    assert TAG.endswith(_tail)
    TAG = TAG[:-len(_tail)] + "_wsc" + _tail
if a.cfob:   # experiment 102: tag part before _r<round>_s<seed>
    assert a.arm in ("T", "P"), "--cfob is for arms T and P"
    assert not (a.lsc or a.lsc_amp or a.cfo_sd or a.wsc or a.shift_aug or a.awgn or a.inner or a.eval_from or a.rel_embed), \
        "experiment 102 runs without augmentation, M1, M3 or M5"
    _tail = f"_r{a.round}_s{a.seed}"
    assert TAG.endswith(_tail)
    TAG = TAG[:-len(_tail)] + (f"_cfobt{round(100 * a.cfob_tail)}" if a.cfob_tail else "_cfob") + {"": "", "auto": "c", "zero": "z"}[a.cfob_cov] + _tail
if a.efloor or a.orb_eval != "rand" or a.orbit_sd:
    _tail = f"_r{a.round}_s{a.seed}"
    assert TAG.endswith(_tail)
    _p114 = (f"_ef{round(100 * a.efloor)}" if a.efloor else "") + ("_oct8" if a.orb_eval == "oct8" else "") + (f"_sd{round(10 * a.orbit_sd)}" if a.orbit_sd else "")
    TAG = TAG[:-len(_tail)] + _p114 + _tail
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # small_run11: CPU fallback (GPU driver mismatch, 12-04)
if DEV == "cpu":
    torch.set_num_threads(int(os.environ.get("RFFI_THREADS", "12")))
t0 = time.time()
assert not os.path.exists(os.path.join(a.workdir, f"{TAG}.json")) or a.selfcheck_only, "json exists: not overwritten"


def log(msg):
    print(f"[small_run {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- front end (torch) and its numpy reference
FS = 25e6
NN_T = torch.arange(256, dtype=torch.float64, device=DEV)
IB = torch.arange(128 - 84, 128 + 85, device=DEV)


def frontend(x, arm):
    """x (B, 2, 256) float tensor on the GPU -> features (B, 3 or 4, 168) float32, scalar f_hat / 20 (B, 1) float32"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    c20 = (z[:, 20:] * z[:, :-20].conj()).sum(1)
    r20 = c20.abs() / torch.sqrt((z[:, :-20].abs() ** 2).sum(1) * (z[:, 20:].abs() ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * z[:, :-80].conj()).sum(1)
    r80 = c80.abs() / torch.sqrt((z[:, :-80].abs() ** 2).sum(1) * (z[:, 80:].abs() ** 2).sum(1) + 1e-300)
    om = (r20 * torch.angle(c20) / 20 + r80 * torch.angle(c80) / 80) / (r20 + r80 + 1e-12)
    zc = z * torch.exp(-1j * om[:, None] * NN_T)
    W = torch.fft.fftshift(torch.fft.fft(zc, dim=1), dim=1)[:, IB]
    P = W[:, 1:] * W[:, :-1].conj()
    pw = W.abs() ** 2
    lp = torch.log10(pw / pw.mean(1, keepdim=True) + 1e-6)
    if arm == "A":
        m = P.abs().mean(1, keepdim=True)
        U = P / torch.sqrt((P.abs() + 1e-6 * m) * m)
        feats = torch.stack([U.real, U.imag, lp[:, 1:] - lp[:, :-1], (lp[:, 1:] + lp[:, :-1]) / 2], 1).float()
    else:   # arms B and R: small_run.py's arm B
        U = P / (P.abs() + 1e-3 * P.abs().mean(1, keepdim=True))
        feats = torch.stack([U.real, U.imag, lp[:, 1:] - lp[:, :-1]], 1).float()
    fk = om * FS / (2 * math.pi) / 1e3
    return feats, torch.stack([fk / 20], 1).float()


def np_reference(x, arm):
    """arm B: exp45_m0.py's cfo_remove + feat_spec (as small_run.py); arm A: the same with the new normalisation"""
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    NN = np.arange(256)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    r20 = np.abs(c20) / np.sqrt((np.abs(z[:, :-20]) ** 2).sum(1) * (np.abs(z[:, 20:]) ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    r80 = np.abs(c80) / np.sqrt((np.abs(z[:, :-80]) ** 2).sum(1) * (np.abs(z[:, 80:]) ** 2).sum(1) + 1e-300)
    om = (r20 * np.angle(c20) / 20 + r80 * np.angle(c80) / 80) / (r20 + r80 + 1e-12)
    zc = z * np.exp(-1j * om[:, None] * NN)
    ib = np.arange(128 - 84, 128 + 85)
    W = np.fft.fftshift(np.fft.fft(zc, axis=1), axes=1)[:, ib]
    P = W[:, 1:] * np.conj(W[:, :-1])
    pw = np.abs(W) ** 2
    lp = np.log10(pw / pw.mean(1, keepdims=True) + 1e-6)
    if arm == "A":
        m = np.abs(P).mean(1, keepdims=True)
        U = P / np.sqrt((np.abs(P) + 1e-6 * m) * m)
        f = np.concatenate([U.real, U.imag, lp[:, 1:] - lp[:, :-1], (lp[:, 1:] + lp[:, :-1]) / 2], 1)
    else:
        U = P / (np.abs(P) + 1e-3 * np.abs(P).mean(1, keepdims=True))
        f = np.concatenate([U.real, U.imag, lp[:, 1:] - lp[:, :-1]], 1)
    return f, om * FS / (2 * np.pi) / 1e3


# ---------------------------------------------------------------- arm R: smooth receiver-response perturbation
_n = torch.arange(256, dtype=torch.float64, device=DEV)
DCT = torch.stack([torch.cos(math.pi * j * (_n + 0.5) / 256) for j in range(a.pert_k)])   # (K, 256), fftshift order
PG = torch.Generator(device=DEV)
PG.manual_seed(a.seed + 13)


def perturb(x, amp_db, ph_rad):
    """x (B, 2, 256) on the GPU -> spectrum times a smooth random complex gain, power renormalised; float32"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    c = torch.randn(len(x), 2, a.pert_k, generator=PG, device=DEV, dtype=torch.float64)
    cur = c @ DCT                                                    # (B, 2, 256)
    cur = cur - cur.mean(2, keepdim=True)
    cur = cur / (cur.std(2, keepdim=True) + 1e-12)
    H = 10 ** (amp_db * cur[:, 0] / 20) * torch.exp(1j * ph_rad * cur[:, 1])
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) * H
    zp = torch.fft.ifft(torch.fft.ifftshift(Z, dim=1), dim=1)
    zp = zp / torch.sqrt((zp.abs() ** 2).mean(1, keepdim=True))
    return torch.stack([zp.real, zp.imag], 1).float()


# ---------------------------------------------------------------- model
class Res(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.c1 = nn.Conv1d(w, w, 5, padding=2 * d, dilation=d)
        self.b1 = nn.BatchNorm1d(w)
        self.c2 = nn.Conv1d(w, w, 5, padding=2 * d, dilation=d)
        self.b2 = nn.BatchNorm1d(w)

    def forward(self, h):
        return F.gelu(h + self.b2(self.c2(F.gelu(self.b1(self.c1(h))))))


def rawspec(x):
    """arm T: B's spectral input, fftshift(fft(z)) / 16, re / im (B, 2, 256) float32"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    return torch.stack([Z.real, Z.imag], 1).float()


def _efloor_body_fn(mod, S, ef):
    t0 = mod.in_norm(mod.patch(S).transpose(1, 2)) * mod.gain
    if ef > 0:
        pj = (S[:, 0] ** 2 + S[:, 1] ** 2).unfold(1, 16, 8).mean(-1).unsqueeze(-1)
        g = pj / (pj + ef)
        u = mod.out_norm(mod.enc(g * t0 + mod.pos))
        return (u * g).sum(1) / (g.sum(1) + 1e-6)
    return mod.out_norm(mod.enc(t0 + mod.pos)).mean(1)


class TinyB(nn.Module):
    def __init__(self, d, layers, heads, ff, dr, n_cls):
        super().__init__()
        self.patch = nn.Conv1d(2, d, kernel_size=16, stride=8)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, 31, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)
        self.efloor = 0.0

    def forward(self, x):
        h = _efloor_body_fn(self, rawspec(x), self.efloor)
        return h, self.head(self.drop(h))


class TinyBR(TinyB):
    """experiment 55 TR: arm T plus a reliability input. e_i = 10 log10(mean power of token i's 16 bins / the largest
    of the 31 tokens), clipped to [-40, 0] dB, / 10; Linear(1, 32) - GELU - Linear(32, d) (last layer zero-initialised,
    created after all of arm T's modules) is added to the normalised tokens"""

    def __init__(self, d, layers, heads, ff, dr, n_cls):
        super().__init__(d, layers, heads, ff, dr, n_cls)
        self.rel = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d))
        nn.init.zeros_(self.rel[2].weight)
        nn.init.zeros_(self.rel[2].bias)

    def rel_in(self, s):
        """s (B, 2, 256) spectrum -> relative token energy / 10, (B, 31, 1)"""
        pw = F.avg_pool1d((s ** 2).sum(1, keepdim=True), kernel_size=16, stride=8).squeeze(1)
        e = 10 * torch.log10(pw / pw.max(1, keepdim=True).values + 1e-12)
        return (e.clamp(-40.0, 0.0) / 10.0).unsqueeze(-1)

    def forward(self, x):
        s = rawspec(x)
        t = self.in_norm(self.patch(s).transpose(1, 2)) * self.gain + self.pos + self.rel(self.rel_in(s))
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


class RelLayer(nn.Module):
    """experiment 57: pre-norm Transformer layer; position enters only through a learned bias on the attention score,
    one value per head and relative offset (j - i). Dropout places as nn.TransformerEncoderLayer."""

    def __init__(self, d, heads, ff, dr, n_tok):
        super().__init__()
        assert d % heads == 0
        self.h, self.dr = heads, dr
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.qkv.weight)   # as nn.MultiheadAttention
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.proj.bias)
        self.rel = nn.Parameter(torch.zeros(heads, 2 * n_tok - 1))
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dr), nn.Linear(ff, d))
        self.drop1, self.drop2 = nn.Dropout(dr), nn.Dropout(dr)
        idx = torch.arange(n_tok)
        self.register_buffer("ridx", idx[None, :] - idx[:, None] + n_tok - 1, persistent=False)

    def forward(self, t):
        n, L, d = t.shape
        q, k, v = self.qkv(self.ln1(t)).reshape(n, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)   # (n, h, L, d/h)
        att = q @ k.transpose(-2, -1) / math.sqrt(d // self.h) + self.rel[:, self.ridx[:L, :L]]         # (n, h, L, L)
        att = F.dropout(att.softmax(-1), self.dr, self.training)
        t = t + self.drop1(self.proj((att @ v).transpose(1, 2).reshape(n, L, d)))
        return t + self.drop2(self.ff(self.ln2(t)))


class TinyE(nn.Module):
    """experiment 57: shift-equivariant tokens (stride-1 filters on raw IQ), relative-position attention, mean readout"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, K):
        super().__init__()
        self.n_tok = 256 - K + 1
        self.patch = nn.Conv1d(2, d, kernel_size=K, stride=1)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.blocks = nn.ModuleList([RelLayer(d, heads, ff, dr, self.n_tok) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)

    def tokens(self, x):
        return self.in_norm(self.patch(x).transpose(1, 2)) * self.gain

    def forward(self, x):
        t = self.tokens(x)
        for blk in self.blocks:
            t = blk(t)
        h = self.out_norm(t).mean(1)
        return h, self.head(self.drop(h))


CANON_C, CANON_L = 8, 33


def _csum(f, W):
    """experiment 59: circular sums f[n] + ... + f[n + W - 1] along the last axis"""
    c = torch.cumsum(torch.cat([f, f[..., :W - 1]], -1), -1)
    c = torch.cat([torch.zeros_like(c[..., :1]), c], -1)
    return c[..., W:] - c[..., :-W]


def acorr_score(x, L):
    """experiment 59: |sum_{m<L} z[n+m] z*[n+m+L]| / sqrt(P1 P2), circular; phase- and CFO-invariant, shift-equivariant"""
    zr, zi = x[:, 0], x[:, 1]
    zr2, zi2 = torch.roll(zr, -L, -1), torch.roll(zi, -L, -1)
    cr, ci = _csum(zr * zr2 + zi * zi2, L), _csum(zi * zr2 - zr * zi2, L)
    p1, p2 = _csum(zr ** 2 + zi ** 2, L), _csum(zr2 ** 2 + zi2 ** 2, L)
    return torch.sqrt(cr ** 2 + ci ** 2) / (torch.sqrt(p1 * p2) + 1e-6)


class TimingCanon(nn.Module):
    """experiment 58: timing score s[n] by a circularly shift-equivariant, carrier-phase-invariant map; tau from the
    angle of the score's first circular harmonic (tau -> tau + s under a circular shift by s)"""

    def __init__(self, fixed=False, lag=0):
        super().__init__()
        self.fixed, self.lag = fixed, lag
        if not fixed:
            self.hr = nn.Parameter(torch.randn(CANON_C, 1, CANON_L) / math.sqrt(2 * CANON_L))
            self.hi = nn.Parameter(torch.randn(CANON_C, 1, CANON_L) / math.sqrt(2 * CANON_L))
            self.mix = nn.Parameter(torch.randn(CANON_C) / math.sqrt(CANON_C))

    def score(self, x):
        if self.lag:
            return acorr_score(x, self.lag)
        if self.fixed:
            return (x ** 2).sum(1)
        p = CANON_L // 2
        xp = torch.cat([x[..., -p:], x, x[..., :p]], -1)   # circular padding
        zr, zi = xp[:, :1], xp[:, 1:]
        yr = F.conv1d(zr, self.hr) - F.conv1d(zi, self.hi)  # complex cross-correlation, (n, C, N)
        yi = F.conv1d(zi, self.hr) + F.conv1d(zr, self.hi)
        return torch.einsum("bcn,c->bn", torch.log1p(yr ** 2 + yi ** 2), self.mix)

    def forward(self, x):
        s = self.score(x)
        N = x.shape[-1]
        ang = 2 * math.pi * torch.arange(N, device=x.device, dtype=s.dtype) / N
        vr, vi = (s * torch.cos(ang)).sum(-1), (s * torch.sin(ang)).sum(-1)
        return N / (2 * math.pi) * torch.atan2(vi, vr), torch.sqrt(vr ** 2 + vi ** 2)


def canon_spec(x, tau):
    """experiment 58: fftshift(fft(z)) / 16 * e^{j 2 pi k tau / N}, k = -N/2 .. N/2 - 1; re / im (n, 2, N), x's dtype"""
    N = x.shape[-1]
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    k = torch.arange(N, device=x.device, dtype=torch.float64) - N // 2
    ph = 2 * math.pi * k[None, :] * tau.double()[:, None] / N
    Zc = Z * torch.polar(torch.ones_like(ph), ph)
    return torch.stack([Zc.real, Zc.imag], 1).to(x.dtype)


class TinyK(TinyB):
    """experiment 58: TinyB on the timing-canonicalised spectrum"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, fixed=False, lag=0):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # body first: same initial weights as arm T
        self.canon = TimingCanon(fixed or lag > 0, lag)

    def forward(self, x):
        tau, _ = self.canon(x)
        t = self.in_norm(self.patch(canon_spec(x, tau)).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


def spec_keep(x):
    """experiment 60: rawspec with x's dtype kept (float64 self-checks); float32 input -> identical to rawspec"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    return torch.stack([Z.real, Z.imag], 1).to(x.dtype)


REF_EPS_LIN, REF_EPS_SYM = 1e-8, 1e-10


class SpecRef(nn.Module):
    """experiment 60: phase-referenced spectrum, S (n, 2, N) = re / im of Z -> Y (n, 2, N); see the file docstring"""

    def __init__(self, mode, K):
        super().__init__()
        self.mode, self.K = mode, K
        if mode == "lin":
            v = torch.zeros(2, 1, K)            # v[0] real taps, v[1] imaginary taps
            v[0, 0, :] = 1.0 / (K - 1)
            v[0, 0, K // 2] = 0.0
            self.v = nn.Parameter(v)
        elif mode == "sym":
            w = torch.zeros(2, K // 2)          # w[0] real, w[1] imaginary; lags 1 .. K//2
            w[0] = 1.0 / (K // 2)
            self.w = nn.Parameter(w)

    def forward(self, S):
        zr, zi = S[:, 0], S[:, 1]
        if self.mode == "mag":
            return torch.stack([torch.sqrt(zr ** 2 + zi ** 2 + 1e-12), torch.zeros_like(zr)], 1)
        if self.mode == "lin":
            p = self.K // 2
            a_, b_ = F.conv1d(S[:, :1], self.v[:1], padding=p)[:, 0], F.conv1d(S[:, :1], self.v[1:], padding=p)[:, 0]   # zr*vr, zr*vi
            c_, d_ = F.conv1d(S[:, 1:], self.v[:1], padding=p)[:, 0], F.conv1d(S[:, 1:], self.v[1:], padding=p)[:, 0]   # zi*vr, zi*vi
            rr, ri = a_ - d_, c_ + b_
            n = torch.sqrt(rr ** 2 + ri ** 2 + REF_EPS_LIN)
            return torch.stack([(zr * rr + zi * ri) / n, (zi * rr - zr * ri) / n], 1)
        qr, qi = 0.0, 0.0
        for m in range(1, self.K // 2 + 1):
            ar, ai = torch.roll(zr, -m, -1), torch.roll(zi, -m, -1)   # Z[k+m]
            br, bi = torch.roll(zr, m, -1), torch.roll(zi, m, -1)     # Z[k-m]
            pr, pi_ = ar * br - ai * bi, ar * bi + ai * br
            qr = qr + self.w[0, m - 1] * pr - self.w[1, m - 1] * pi_
            qi = qi + self.w[0, m - 1] * pi_ + self.w[1, m - 1] * pr
        sr, si = zr ** 2 - zi ** 2, 2 * zr * zi                       # Z^2
        n = torch.sqrt((zr ** 2 + zi ** 2) * (qr ** 2 + qi ** 2) + REF_EPS_SYM)
        return torch.stack([(sr * qr + si * qi) / n, (si * qr - sr * qi) / n], 1)


class TinyS(TinyB):
    """experiment 60: TinyB on the phase-referenced spectrum"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, mode, K):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # body first: same initial weights as arm T (SpecRef draws nothing)
        self.ref = SpecRef(mode, K)

    def forward(self, x):
        t = self.in_norm(self.patch(self.ref(spec_keep(x))).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


def cis_feat(x, win):
    """experiment 77: channel-independent spectrogram (Shen et al.'s CIS) of windows x (B, 2, n) (time-domain re / im):
    boxcar frames of `win` samples, hop win // 2, |FFT|^2 per frame, log10 of the ratio of adjacent frames ->
    (B, frames - 1, win); eps = 1e-6 x the mean frame power, so a complex gain of the window leaves it unchanged"""
    re, im = x[:, 0].double(), x[:, 1].double()
    fr = torch.complex(re.unfold(1, win, win // 2), im.unfold(1, win, win // 2))
    P = torch.fft.fft(fr, dim=-1).abs().pow(2)
    eps = 1e-6 * P.mean(dim=(1, 2), keepdim=True)
    return torch.log10((P[:, 1:] + eps) / (P[:, :-1] + eps)).float()


class TinyC(nn.Module):
    """experiment 77, arm C: TinyB's Transformer body on CIS tokens (one token per adjacent-frame pair, Linear(win, d));
    window 256, --cis_win 16 -> 30 tokens"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, win, n=256):
        super().__init__()
        self.win = win
        nt = (n - win) // (win // 2)
        self.embed = nn.Linear(win, d)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, nt, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)

    def forward(self, x):
        t = self.in_norm(self.embed(cis_feat(x, self.win))) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


class TinyO(TinyB):
    """experiment 61: orbit pooling of TinyB's pooled features over circular shifts S (phase ramps on the spectrum)"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, shifts, wmode="none"):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # same initial weights as arm T (nothing else is drawn)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)
        self.drop_k, self.keep_branches, self.gen, self.branch_logits, self.last_w = 0, False, None, None, None   # experiment 62
        self.wmode, self.last_wts, self.last_scores = wmode, None, None   # experiment 66
        if wmode != "none":   # zero-initialised score layer, no random numbers drawn
            self.score_w = nn.Parameter(torch.zeros(d))
            self.score_b = nn.Parameter(torch.zeros(1))

    def body(self, S):
        t = self.in_norm(self.patch(S).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

    def forward(self, x):
        Z = spec_keep(x)
        n, _, N = Z.shape
        k = torch.arange(N, device=x.device, dtype=torch.float64) - N // 2          # fftshift order (signed bins)
        ph = -2 * math.pi * self.shifts[:, None] * k[None, :] / N                    # (m, N): circular shift by s
        c, s_ = torch.cos(ph).to(Z.dtype), torch.sin(ph).to(Z.dtype)
        zr, zi = Z[:, 0:1], Z[:, 1:2]                                               # (n, 1, N)
        Sm = torch.stack([zr * c[None] - zi * s_[None], zr * s_[None] + zi * c[None]], 2)   # (n, m, 2, N)
        m = Sm.shape[1]
        H = self.body(Sm.reshape(n * m, 2, N)).reshape(n, m, -1)
        if self.training and self.drop_k:   # experiment 62 OPD: each sample averages a random subset of drop_k branches
            idx = torch.rand(n, m, device=H.device, generator=self.gen).argsort(1)[:, :self.drop_k]
            w = torch.zeros(n, m, device=H.device, dtype=H.dtype).scatter_(1, idx, 1.0 / self.drop_k)
            self.last_w = w
            h = (H * w[..., None]).sum(1)
        elif self.wmode != "none":   # experiment 66: posterior-weighted orbit
            sc = H @ self.score_w + self.score_b                                   # (n, m)
            lw = torch.log_softmax(sc, 1)
            self.last_scores, self.last_wts = sc.detach(), lw.exp().detach()
            h = (H * lw.exp()[..., None]).sum(1)
            if self.wmode == "mix":
                z = self.head(self.drop(H))                                        # (n, m, C)
                if self.training and self.keep_branches:
                    self.branch_logits = z
                return h, torch.logsumexp(lw[..., None] + torch.log_softmax(z, -1), 1)
        else:
            h = H.mean(1)
        if self.training and self.keep_branches:   # experiment 62 OPS / OPC: per-branch logits for the orbit loss
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))


import exp80_modules2 as E80  # noqa: E402
K80 = np.arange(-128, 128)
CAND80 = np.nonzero(np.abs(K80) <= 83)[0]


def spec80(x):
    """experiment 80: the complex 256-bin spectrum fftshift(fft(z)) / 16 in float64 (arm T's rawspec before the split)"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    return torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0


class TinyBL(TinyB):
    """experiment 80 B1: arm T with M1 in front (no extra parameters, no random numbers drawn at construction)"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, amp=False):
        super().__init__(d, layers, heads, ff, dr, n_cls)
        self.lsc = E80.LSCAmp(K80, CAND80, 83.0) if amp else E80.LSC(K80, CAND80, 256, 83.0)

    def spec(self, x):
        with torch.no_grad():
            Z = self.lsc(spec80(x))
        return torch.stack([Z.real, Z.imag], 1).to(x.dtype)

    def forward(self, x):
        t = self.in_norm(self.patch(self.spec(x)).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


class TinyP(TinyB):
    """experiment 80 arm P (M2): TinyB's body on 9 copies, features averaged; optional M1 in front"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, use_lsc, smin, smax, k_copies, seed):
        super().__init__(d, layers, heads, ff, dr, n_cls)
        self.lsc = (E80.LSCAmp(K80, CAND80, 83.0) if use_lsc == "amp" else E80.LSC(K80, CAND80, 256, 83.0)) if use_lsc else None
        self.orb = E80.PhaseOrbit(K80, np.arange(256), 256, smin, smax, k_copies - 1, seed)
        self.keep_branches, self.branch_logits = False, None

    def body(self, S):
        return _efloor_body_fn(self, S, self.efloor)

    def copies(self, x, gs=None):
        Z = spec80(x)
        if self.lsc is not None:
            Z = self.lsc(Z)
        g, s = gs if gs is not None else (self.orb.sample(len(Z), Z.device) if self.training else self.orb.fixed(len(Z), Z.device))
        ph = self.orb.phases(Z, g, s)                                              # (B, 8, 256)
        Zs = torch.cat([Z[:, None], Z[:, None] * torch.exp(1j * ph)], 1)           # (B, 9, 256)
        return torch.stack([Zs.real, Zs.imag], 2).to(x.dtype)                      # (B, 9, 2, 256)

    def forward(self, x):
        with torch.no_grad():
            S = self.copies(x)
        n, m = S.shape[:2]
        H = self.body(S.reshape(n * m, 2, S.shape[-1])).reshape(n, m, -1)
        h = H.mean(1)
        if self.training and self.keep_branches:
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))


import exp82_modules as E82  # noqa: E402


class TinyPQ(TinyP):
    """experiment 82: M3 (CFO orbit) alone (arm Q, phase=False) or before M2's TPh all-passes (arm P with --cfo_sd, phase=True);
    no extra parameters, no random numbers drawn at construction"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, phase, smin, smax, k_copies, seed, cfo_sd):
        super().__init__(d, layers, heads, ff, dr, n_cls, None, smin if phase else 0, smax if phase else 0, k_copies, seed)
        self.use_phase = bool(phase)
        self.cfo = E82.CFOOrbit(cfo_sd, k_copies - 1, seed)

    def copies(self, x, gs=None, ds=None):
        z = torch.complex(x[:, 0].double(), x[:, 1].double())
        Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0                         # = spec80(x)
        dl = ds if ds is not None else (self.cfo.sample(len(z), z.device) if self.training else self.cfo.fixed(len(z), z.device))
        Zc = torch.fft.fftshift(torch.fft.fft(z[:, None, :] * torch.exp(1j * self.cfo.phase(dl)), dim=-1), dim=-1) / 16.0
        if self.use_phase:
            g, s = gs if gs is not None else (self.orb.sample(len(Z), Z.device) if self.training else self.orb.fixed(len(Z), Z.device))
            Zc = Zc * torch.exp(1j * self.orb.phases(Z, g, s))
        Zs = torch.cat([Z[:, None], Zc], 1)                                                   # (B, 9, 256)
        return torch.stack([Zs.real, Zs.imag], 2).to(x.dtype)                                # (B, 9, 2, 256)


def delta_rule(q, k, v, g, beta):
    """q, k, v (B, L, H, dk); g, beta (B, L, H) -> o (B, L, H, dk) float32. Qwen3.5's torch_recurrent_gated_delta_rule
    with use_qk_l2norm_in_kernel=True and a zero initial state (written without in-place writes, for autograd)"""
    q, k, v, beta, g = [t_.transpose(1, 2).float() for t_ in (q, k, v, beta, g)]
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / (q.shape[-1] ** 0.5)
    S = torch.zeros(k.shape[0], k.shape[1], k.shape[3], v.shape[3], dtype=v.dtype, device=v.device)
    outs = []
    for i in range(k.shape[2]):
        S = S * g[:, :, i].exp()[..., None, None]
        kv = (S * k[:, :, i].unsqueeze(-1)).sum(-2)
        delta = (v[:, :, i] - kv) * beta[:, :, i].unsqueeze(-1)
        S = S + k[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((S * q[:, :, i].unsqueeze(-1)).sum(-2))
    return torch.stack(outs, 2).transpose(1, 2)


def np_delta_rule(q, k, v, g, beta):
    """numpy float64 reference in matrix form, per sample and head: S <- alpha S; S <- S + beta k (v - S^T k)^T; o = S^T q"""
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(q.shape[-1])
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    o = np.zeros_like(v)
    for b in range(q.shape[0]):
        for h in range(q.shape[2]):
            S = np.zeros((k.shape[3], v.shape[3]))
            for i in range(q.shape[1]):
                S = np.exp(g[b, i, h]) * S
                S = S + beta[b, i, h] * np.outer(k[b, i, h], v[b, i, h] - S.T @ k[b, i, h])
                o[b, i, h] = S.T @ q[b, i, h]
    return o


class DeltaBlock(nn.Module):
    """pre-norm residual block: Qwen3.5 Gated DeltaNet mixer (width d, `heads` heads) + arm T's feed-forward sub-layer"""

    def __init__(self, d, heads, ff, dr):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv1d = nn.Conv1d(3 * d, 3 * d, kernel_size=4, groups=3 * d, padding=3, bias=False)
        self.in_proj_z = nn.Linear(d, d, bias=False)
        self.in_proj_b = nn.Linear(d, heads, bias=False)
        self.in_proj_a = nn.Linear(d, heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(0.01, 16)))
        self.norm_w = nn.Parameter(torch.ones(self.dk))
        self.out_proj = nn.Linear(d, d, bias=False)
        self.drop1 = nn.Dropout(dr)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dr), nn.Linear(ff, d))
        self.drop2 = nn.Dropout(dr)

    def gates(self, x):
        """x: normalised tokens (B, L, d) -> g = log alpha, beta, both (B, L, H)"""
        return (-self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias),
                torch.sigmoid(self.in_proj_b(x)))

    def mix(self, x):
        B_, L, d = x.shape
        qkv = F.silu(self.conv1d(self.in_proj_qkv(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        q, k, v = [t_.reshape(B_, L, self.h, self.dk) for t_ in qkv.split(d, -1)]
        g, beta = self.gates(x)
        o = delta_rule(q, k, v, g, beta)
        z = self.in_proj_z(x).reshape(B_, L, self.h, self.dk)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w * F.silu(z.float())
        return self.out_proj(o.reshape(B_, L, d).to(x.dtype))

    def forward(self, t):
        t = t + self.drop1(self.mix(self.ln1(t)))
        return t + self.drop2(self.ff(self.ln2(t)))


import exp84_modules as E84  # noqa: E402


class WSCBranch(nn.Module):
    """experiment 84, M5: window self-calibration branch; gamma starts at 0; no dropout (no random numbers in forward)"""

    def __init__(self, d_out, d=32, heads=2, ff=64, eps=0.05, p=20, n_per=12):
        super().__init__()
        self.p, self.n_per, self.eps = int(p), int(n_per), float(eps)
        self.emb = nn.Linear(2 * self.p + 1, d)
        self.blk = DeltaBlock(d, heads, ff, 0.0)
        self.blk.drop1, self.blk.drop2 = nn.Identity(), nn.Identity()
        self.blk.ff[2] = nn.Identity()
        self.norm = nn.LayerNorm(d)
        self.W = nn.Linear(d, d_out, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def tokens(self, x):
        """x (B, 2, 256) -> period-token features (B, n_per, 2 p + 1) float64 and r20 (B,) float64"""
        z = torch.complex(x[:, 0].double(), x[:, 1].double())
        Y = torch.fft.fft(z[:, :self.p * self.n_per].reshape(-1, self.n_per, self.p), dim=-1)
        T = Y.mean(1, keepdim=True)
        a2 = T.abs() ** 2
        u = Y * T.conj() / (a2 + self.eps ** 2 * a2.mean(-1, keepdim=True))
        e = (Y.abs() ** 2).sum(-1)
        le = torch.log(e / e.mean(1, keepdim=True).clamp(min=1e-30) + 1e-6)
        c20 = (z[:, 20:] * z[:, :-20].conj()).sum(1)
        r20 = c20.abs() / torch.sqrt((z[:, :-20].abs() ** 2).sum(1) * (z[:, 20:].abs() ** 2).sum(1) + 1e-300)
        return torch.cat([u.real, u.imag, le[..., None]], -1), r20

    def forward(self, x):
        with torch.no_grad():
            f, r20 = self.tokens(x)
        o = self.norm(self.blk(self.emb(f.float())))
        return self.gamma * self.W(o.mean(1) * r20.float()[:, None])


def _cuda_devices():
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


class TinyBW(TinyB):
    """experiment 84 B6: arm T plus M5 (the branch is built inside a forked RNG: TinyB's weights and the stream unchanged)"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, wsc_kw, seed):
        super().__init__(d, layers, heads, ff, dr, n_cls)
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(seed + 84)
            self.wsc = WSCBranch(d, **wsc_kw)

    def main(self, x):
        t = self.in_norm(self.patch(rawspec(x)).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

    def forward(self, x):
        h = self.main(x) + self.wsc(x)
        return h, self.head(self.drop(h))


class TinyPW(TinyP):
    """experiment 84 B7: arm P (M2) plus M5; the branch is computed once on the original window"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, smin, smax, k_copies, seed, wsc_kw):
        super().__init__(d, layers, heads, ff, dr, n_cls, None, smin, smax, k_copies, seed)
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(seed + 84)
            self.wsc = WSCBranch(d, **wsc_kw)

    def forward(self, x):
        with torch.no_grad():
            S = self.copies(x)
        n, m = S.shape[:2]
        H = self.body(S.reshape(n * m, 2, S.shape[-1])).reshape(n, m, -1)
        w = self.wsc(x)
        h = H.mean(1) + w
        if self.training and self.keep_branches:
            self.branch_logits = self.head(self.drop(H + w[:, None]))
        return h, self.head(self.drop(h))


import cfob3 as CFOB  # noqa: E402  (experiment 102; cfob3 = cfob2 (tail of experiment 103) + the removal strength of experiment 109)


class TinyBF(TinyB):
    """experiment 102: arm T + M6 (front-end shrinkage CFO removal, drift-marginalised CFO FiLM); the branch is built inside
    a forked RNG (seed + 102): TinyB's weights and the training stream are those of arm T"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, cal, drift, seed):
        super().__init__(d, layers, heads, ff, dr, n_cls)
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(seed + CFOB.SEED_OFFSET)
            self.cfob = CFOB.CFOBranch(d, cal, drift, seed=seed, tail=CFOB_TAIL, rm_G=CFOB_G)

    def forward(self, x):
        with torch.no_grad():
            xd, u, lam = self.cfob.front(x)[:3]
        a_, b_ = self.cfob(u, lam)
        h = CFOB.film_body(self, rawspec(xd), a_, b_)
        return h, self.head(self.drop(h))


class TinyPF(TinyP):
    """experiment 102: arm P (M2) + M6; M2's copies are made from the derotated window and share one FiLM"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, smin, smax, k_copies, seed, cal, drift):
        super().__init__(d, layers, heads, ff, dr, n_cls, None, smin, smax, k_copies, seed)
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(seed + CFOB.SEED_OFFSET)
            self.cfob = CFOB.CFOBranch(d, cal, drift, seed=seed, tail=CFOB_TAIL, rm_G=CFOB_G)

    def forward(self, x):
        with torch.no_grad():
            xd, u, lam = self.cfob.front(x)[:3]
            S = self.copies(xd)
        n, m = S.shape[:2]
        a_, b_ = self.cfob(u, lam)
        H = CFOB.film_body(self, S.reshape(n * m, 2, S.shape[-1]), a_.repeat_interleave(m, 0),
                           b_.repeat_interleave(m, 0)).reshape(n, m, -1)
        h = H.mean(1)
        if self.training and self.keep_branches:
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))


class DeltaB(nn.Module):
    """arm D: arm T's tokens, n_delta delta-rule blocks, then (layers - n_delta) of arm T's Transformer layers"""

    def __init__(self, d, layers, n_delta, heads, ff, dr, n_cls):
        super().__init__()
        self.patch = nn.Conv1d(2, d, kernel_size=16, stride=8)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, 31, d) * 0.02)
        self.blocks = nn.ModuleList([DeltaBlock(d, heads, ff, dr) for _ in range(n_delta)] + [
            nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers - n_delta)])
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)

    def forward(self, x):
        t = self.in_norm(self.patch(rawspec(x)).transpose(1, 2)) * self.gain + self.pos
        for blk in self.blocks:
            t = blk(t)
        h = self.out_norm(t).mean(1)
        return h, self.head(self.drop(h))


class TinyF(nn.Module):
    """arm F: arm T's Transformer on NB's input (arm B features, 3 x 168) -> 41 tokens; CFO scalar before the head"""

    def __init__(self, d, layers, heads, ff, dr, n_cls):
        super().__init__()
        self.patch = nn.Conv1d(3, d, kernel_size=8, stride=4)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, 41, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d + 1, n_cls)

    def forward(self, x):
        f, s = frontend(x, "B")
        t = self.in_norm(self.patch(f).transpose(1, 2)) * self.gain + self.pos
        h = torch.cat([self.out_norm(self.enc(t)).mean(1), s], 1)
        return h, self.head(self.drop(h))


class SpecNet(nn.Module):
    def __init__(self, arm, w, dr, n_cls):
        super().__init__()
        self.arm = arm
        c_in = 4 if arm == "A" else 3
        self.inp = nn.Sequential(nn.BatchNorm1d(c_in), nn.Conv1d(c_in, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU())
        self.blocks = nn.Sequential(Res(w, 1), Res(w, 2), Res(w, 4))
        self.down = nn.Sequential(nn.Conv1d(w, w, 4, stride=4), nn.BatchNorm1d(w), nn.GELU())
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(w * 42 + 1, n_cls)

    def forward(self, x):
        f, s = frontend(x, self.arm)
        h = self.down(self.blocks(self.inp(f))).flatten(1)
        h = torch.cat([h, s], 1)
        return h, self.head(self.drop(h))


# ---------------------------------------------------------------- data (authors' functions)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
OUTER_TEST = list(rx_test)
if a.inner:   # experiment 78: inner split of the training receivers; the outer test receivers are never used
    _k, _K = (int(v) for v in a.inner.split("/"))
    _n = len(rx_train)
    _held = list(rx_train[_k * _n // _K:(_k + 1) * _n // _K])
    rx_train, rx_test = [r for r in rx_train if r not in _held], _held
    assert len(rx_test) > 0 and not set(rx_test) & set(OUTER_TEST) and not set(rx_train) & set(OUTER_TEST), "inner split touches the outer test receivers"
    print(f"experiment 78 inner split {a.inner}: train {rx_train} held out {rx_test} (outer test {OUTER_TEST} unused)", flush=True)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
log(f"{a.dataset}: train rx {rx_train} test rx {rx_test} train {x_tr.shape} val {x_va.shape}")
CFOB_CAL = CFOB_DRIFT = CFOB_HIER = None
CFOB_TAIL = float(a.cfob_tail)   # experiment 103
assert CFOB_TAIL == 0 or a.cfob, "--cfob_tail needs --cfob"
CFOB_G = None   # experiment 109: None = M6's removal
assert not a.cfob_cov or a.cfob, "--cfob_cov needs --cfob"
if a.cfob:   # experiment 102: calibration from the TRAINING windows only (training receivers x days 1-2 minus the validation split)
    import cfo_shrink as CS  # noqa: E402
    import dmc_h as DH  # noqa: E402
    _np_state = np.random.get_state()
    _cw, _cs, _cy, _cu = [], [], [], []
    for _r in rx_train:
        for _d in (1, 2):
            _xx, _yy = load_single_dataset(a.dataset, _r, _d, TX, "non_equalized")[:2]
            _w_, _s_ = CS.feats(_xx[:, 0].astype(np.float64) + 1j * _xx[:, 1].astype(np.float64))
            _cw.append(_w_), _cs.append(_s_), _cy.append(np.asarray(_yy).astype(int)), _cu.append(np.full(len(_w_), _r * 10 + _d))
    _cw, _cs, _cy, _cu = (np.concatenate(v_) for v_ in (_cw, _cs, _cy, _cu))
    _, _cv = train_test_split(np.arange(len(_cu)), test_size=0.3, random_state=a.seed)
    assert np.array_equal(_cy[_cv], y_va), "experiment 102: calibration split differs from the validation split: stop"
    _ct = np.ones(len(_cu), bool)
    _ct[_cv] = False
    CFOB_CAL = CS.calibrate(_cw[_ct], _cs[_ct], _cy[_ct], _cu[_ct])
    _rel = _ct & (_cs >= 3)
    _hm = DH.fit(_cw[_rel], _cy[_rel], _cu[_rel], TX)
    if _hm is not None:
        CFOB_HIER = dict(tau_rx=float(_hm["tau_rx"]), tau_c=[float(v_) for v_ in _hm["tau_c"]], n_units=int(_hm["n_units"]))
        CFOB_DRIFT = dict(kind="gauss", tau=float(np.sqrt(_hm["tau_rx"] ** 2 + np.median(_hm["tau_c"]) ** 2)))
    else:
        CFOB_DRIFT = dict(kind="box", D=5e-6 * 2.462e9 / 1e3)
    if a.cfob_cov == "zero":   # experiment 109
        CFOB_G = 0.0
    elif a.cfob_cov == "auto":
        CFOB_G = float(CFOB_DRIFT["tau"] ** 2 * CFOB.h_of_k(len(rx_train)) if _hm is not None else CFOB_DRIFT["D"] ** 2 / 3)
    np.random.set_state(_np_state)
    del _cw, _cs, _cy, _cu, _ct, _rel
    log(f"exp102 calibration (training windows only): mu_p {CFOB_CAL['mu_p']:.3f} kHz, sig_p {CFOB_CAL['sig_p']:.3f} kHz, "
        f"sig(s) {np.round(CFOB_CAL['sig_b'], 2).tolist()}; drift {CFOB_DRIFT}; hierarchical {CFOB_HIER}")
    log(f"exp109 removal: {a.cfob_cov or 'M6'}; G {CFOB_G} kHz^2; training receivers {len(rx_train)}")

# self-check: torch front end == exp45 numpy definition (both arms)
xs = np.ascontiguousarray(x_va[:2000], dtype=np.float32)
chk = {}
for arm in ("B", "A"):
    with torch.no_grad():
        ft, st = frontend(torch.from_numpy(xs).to(DEV), arm)
    fn, fk = np_reference(xs, arm)
    chk[arm] = dict(feat=float(np.abs(ft.reshape(len(xs), -1).cpu().numpy() - fn).max()),
                    scal=float(np.abs(st.cpu().numpy() - (fk / 20)[:, None]).max()))
log(f"self-check front end vs numpy (max |diff|, need <= 1e-4): {chk}")
assert all(v["feat"] <= 1e-4 and v["scal"] <= 1e-4 for v in chk.values()), "front-end self-check failed: stop"
chk["device"] = dict(name=DEV, threads=torch.get_num_threads())   # small_run11 (after the front-end check)
with torch.no_grad():
    xg = torch.from_numpy(xs).to(DEV)
    p0 = perturb(xg, 0.0, 0.0)
    p1 = perturb(xg, a.pert_db, a.pert_rad)
    chk["perturb"] = dict(identity=float((p0 - xg).abs().max()), power=float((p1 ** 2).sum((1, 2)).mean() / 256),
                          changed=float((p1 - xg).abs().mean()))
PG.manual_seed(a.seed + 13)   # the self-check draws do not move the training stream
log(f"self-check perturbation (identity <= 1e-5, power 1): {chk['perturb']}")
with torch.no_grad():
    rt = rawspec(torch.from_numpy(xs).to(DEV)).cpu().numpy()
zn = xs[:, 0].astype(np.float64) + 1j * xs[:, 1].astype(np.float64)
Zn = np.fft.fftshift(np.fft.fft(zn, axis=1), axes=1) / 16.0
chk["rawspec"] = float(np.abs(rt - np.stack([Zn.real, Zn.imag], 1)).max())
log(f"self-check arm T spectral input vs numpy (need <= 1e-4): {chk['rawspec']}")
assert chk["rawspec"] <= 1e-4, "arm T input self-check failed: stop"
assert chk["perturb"]["identity"] <= 1e-5 and abs(chk["perturb"]["power"] - 1) <= 1e-4 and chk["perturb"]["changed"] > 1e-3, \
    "perturbation self-check failed: stop"
# experiment 50 self-checks; the torch RNG state is restored afterwards, so model initialisation is as in small_run3.py
_rng_cpu, _rng_cuda = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if DEV == "cuda" else None)
_r = np.random.RandomState(0)
_q, _k, _v = [_r.randn(3, 31, 4, 16) for _ in range(3)]
_g, _b = -np.exp(_r.randn(3, 31, 4)), 1 / (1 + np.exp(-_r.randn(3, 31, 4)))
with torch.no_grad():
    _o = delta_rule(*[torch.from_numpy(t_).float().to(DEV) for t_ in (_q, _k, _v, _g, _b)]).cpu().numpy()
chk["delta_rule"] = float(np.abs(_o - np_delta_rule(_q, _k, _v, _g, _b)).max())
_blk = DeltaBlock(a.d_model, a.heads, a.ff, a.dropout).to(DEV).eval()
_tok = TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX).to(DEV).eval()
with torch.no_grad():
    _t = _tok.in_norm(_tok.patch(rawspec(torch.from_numpy(xs).to(DEV))).transpose(1, 2)) * _tok.gain + _tok.pos
    _gg, _bb = _blk.gates(_blk.ln1(_t))
    _al = _gg.exp()
    _ok_mix = bool(torch.isfinite(_blk(_t)).all())
chk["gates"] = dict(alpha_min=float(_al.min()), alpha_max=float(_al.max()), beta_min=float(_bb.min()),
                    beta_max=float(_bb.max()), finite=_ok_mix)
_np = lambda m_: sum(q_.numel() for q_ in m_.parameters())
chk["params"] = dict(T=_np(TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX)),
                     D=_np(DeltaB(a.d_model, a.layers, a.n_delta, a.heads, a.ff, a.dropout, TX)),
                     F=_np(TinyF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX)))
del _blk, _tok
torch.set_rng_state(_rng_cpu)
if _rng_cuda is not None:
    torch.cuda.set_rng_state_all(_rng_cuda)
log(f"self-check delta rule vs numpy (need <= 1e-4): {chk['delta_rule']}; gates on real tokens (inside (0, 1)): "
    f"{chk['gates']}; parameters (D <= 1.10 T): {chk['params']}")
assert chk["delta_rule"] <= 1e-4, "delta-rule self-check failed: stop"
assert (0 < chk["gates"]["alpha_min"] and chk["gates"]["alpha_max"] < 1 and 0 < chk["gates"]["beta_min"]
        and chk["gates"]["beta_max"] < 1 and chk["gates"]["finite"]), "gate self-check failed: stop"
assert chk["params"]["D"] <= 1.10 * chk["params"]["T"], "arm D too large: stop"
if a.selfcheck_only:
    log("self-check only: done")
    sys.exit(0)

# ---------------------------------------------------------------- experiment 54: window states, TW weights
EXP54 = bool(a.state_weight or a.proto)
W_S = np.ones(5)
if EXP54:
    assert a.arm == "T", "experiment 54 switches are for arm T only"
    import resync_eval as rse  # noqa: E402
    import fresh_data2 as fdat  # noqa: E402

    def window_states(x):
        """x (N, 2, 256) -> state (0 aligned, 1 late, 2 truncated, 3 weak, 4 no L-STF; the B files' code), cls, snr0"""
        info = rse.estimate(rse.to_complex(x).astype(np.complex128), rse.T_REF)
        s0 = fdat.snr0(x)
        cls, D = info["cls"].astype(int), info["D"].astype(int)
        return np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))), cls, s0

    ST_TR, _, _ = window_states(x_tr)
    ST_VA, CLS_VA, S0_VA = window_states(x_va)
    p_s = np.bincount(ST_TR, minlength=5) / len(ST_TR)
    if a.state_weight:
        W_S = np.where(p_s > 0, p_s, 1.0) ** (-a.state_weight)
        W_S = W_S / W_S[ST_TR].mean()
    chk["exp54"] = dict(train_p=p_s.tolist(), val_p=(np.bincount(ST_VA, minlength=5) / len(ST_VA)).tolist(),
                        weights=W_S.tolist(), mean_weight=float(W_S[ST_TR].mean()))
    log(f"exp54 states (aligned / late / truncated / weak / no L-STF): {chk['exp54']}")
    assert abs(chk["exp54"]["mean_weight"] - 1) <= 1e-6, "weight self-check failed: stop"
    np.savez_compressed(os.path.join(a.workdir, f"states_{TAG}.npz"), train_state=ST_TR.astype(np.int8),
                        val_state=ST_VA.astype(np.int8), val_cls=CLS_VA.astype(np.int8), val_snr0=S0_VA.astype(np.float32))
else:
    ST_TR, ST_VA = np.zeros(len(x_tr), np.int64), np.zeros(len(x_va), np.int64)
W_T = torch.tensor(W_S, dtype=torch.float32, device=DEV)

DL = torch.utils.data.DataLoader
TD = torch.utils.data.TensorDataset
train_loader = DL(TD(torch.Tensor(x_tr), torch.Tensor(y_tr), torch.from_numpy(ST_TR.astype(np.int64))), batch_size=a.bs, shuffle=True)
val_loader = DL(TD(torch.Tensor(x_va), torch.Tensor(y_va), torch.from_numpy(ST_VA.astype(np.int64))), batch_size=a.eval_bs, shuffle=False)
_rng_m = torch.get_rng_state()
WSC_KW = dict(d=a.wsc_d, heads=a.wsc_heads, ff=a.wsc_ff, eps=a.wsc_eps)   # experiment 84
model = (TinyBF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, CFOB_CAL, CFOB_DRIFT, a.seed) if (a.cfob and a.arm == "T")
         else TinyPF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.phs_min, a.phs_max, a.phs_k, a.seed, CFOB_CAL, CFOB_DRIFT) if (a.cfob and a.arm == "P")
         else TinyBW(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, WSC_KW, a.seed) if (a.wsc and a.arm == "T")
         else TinyPW(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.phs_min, a.phs_max, a.phs_k, a.seed, WSC_KW) if (a.wsc and a.arm == "P")
         else TinyBR(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if (a.arm == "T" and a.rel_embed)
         else TinyBL(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.lsc_amp) if (a.arm == "T" and (a.lsc or a.lsc_amp))
         else TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if a.arm == "T"
         else DeltaB(a.d_model, a.layers, a.n_delta, a.heads, a.ff, a.dropout, TX) if a.arm == "D"
         else TinyE(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.tok_kernel) if a.arm == "E"
         else TinyK(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.canon == "fixed", a.canon_lag if a.canon == "acorr" else 0) if a.arm == "K"
         else TinyS(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.ref, a.ref_taps) if a.arm == "S"
         else TinyPQ(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.arm == "P", a.phs_min, a.phs_max, a.phs_k, a.seed, a.cfo_sd) if (a.arm == "Q" or (a.arm == "P" and a.cfo_sd))
         else TinyP(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, "amp" if a.lsc_amp else ("full" if a.lsc else None), a.phs_min, a.phs_max, a.phs_k, a.seed) if a.arm == "P"
         else TinyO(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step)), a.orbit_weight) if a.arm == "O"
         else TinyF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if a.arm == "F"
         else TinyC(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.cis_win) if a.arm == "C"
         else SpecNet(a.arm, a.width, a.dropout, TX)).to(DEV)
n_par = sum(q.numel() for q in model.parameters())
if a.efloor:
    assert a.arm in ("T", "P"), "--efloor is for arms T and P"
    model.efloor = float(a.efloor)
if a.orb_eval == "oct8":
    assert a.arm == "P" and model.orb.kc == 8, "--orb_eval oct8 requires arm P with phs_k == 9"
    _s3 = 1.0 / math.sqrt(3.0)
    model.orb.eval_g = np.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [_s3, _s3, _s3], [-_s3, -_s3, -_s3],
    ], dtype=np.float64)
    model.orb.eval_s = (np.linspace(a.phs_min, a.phs_max, 8).round().astype(int) if a.phs_max > 0 else np.zeros(8, int))
if a.efloor or a.orb_eval == "oct8" or a.orbit_sd:
    _c114 = dict(params=int(n_par), params_T=int(chk["params"]["T"]), efloor=float(a.efloor), orb_eval=a.orb_eval, orbit_sd=float(a.orbit_sd))
    assert n_par == chk["params"]["T"], "exp114: parameter count differs from arm T: stop"
    if a.efloor:
        with torch.no_grad():
            _S16 = rawspec(torch.from_numpy(np.ascontiguousarray(xs[:16])).to(DEV))
            _gt = ((_S16[:, 0] ** 2 + _S16[:, 1] ** 2).unfold(1, 16, 8).mean(-1) / ((_S16[:, 0] ** 2 + _S16[:, 1] ** 2).unfold(1, 16, 8).mean(-1) + a.efloor)).cpu().numpy()
        _Sn = _S16.cpu().numpy()
        _gn = np.stack([((_Sn[:, 0, 8 * j_:8 * j_ + 16] ** 2 + _Sn[:, 1, 8 * j_:8 * j_ + 16] ** 2).mean(1)) for j_ in range(31)], 1)
        _gn = _gn / (_gn + a.efloor)
        _c114["gate_vs_numpy"] = float(np.abs(_gt - _gn).max())
        _c114["gate_oob_med"] = float(np.median(_gn[:, [0, 1, 29, 30]]))
        _c114["gate_inb_med"] = float(np.median(_gn[:, 10:21]))
        assert _c114["gate_vs_numpy"] <= 1e-6, "exp114: energy gate differs from numpy: stop"
    if a.orb_eval == "oct8":
        _c114["oct8_norm_err"] = float(np.abs(np.linalg.norm(model.orb.eval_g, axis=1) - 1.0).max())
        _c114["oct8_mean_err"] = float(np.abs(model.orb.eval_g.mean(0)).max())
        assert _c114["oct8_norm_err"] <= 1e-12 and _c114["oct8_mean_err"] <= 1e-12, "exp114: oct8 geometry check failed: stop"
    chk["exp114"] = _c114
    log(f"exp114 self-check: {_c114}")
if a.lsc or a.lsc_amp or a.arm == "P":   # experiment 80: M1 template and the registered self-checks (no torch random numbers drawn)
    _c80 = dict(params=int(n_par), params_T=int(chk["params"]["T"]))
    assert a.wsc or a.cfob or n_par == chk["params"]["T"], "experiment 80: parameter count differs from arm T: stop"   # experiments 84, 102 check their own
    _xv = np.ascontiguousarray(xs[:256]).astype(np.float64)
    _Zv = np.fft.fftshift(np.fft.fft(_xv[:, 0] + 1j * _xv[:, 1], axis=1), axes=1) / 16.0
    if a.lsc:
        _ix = np.linspace(0, len(x_tr) - 1, min(20000, len(x_tr))).astype(int)
        _xt = x_tr[_ix].astype(np.float64)
        _Zt = np.fft.fftshift(np.fft.fft(_xt[:, 0] + 1j * _xt[:, 1], axis=1), axes=1) / 16.0
        _ref, _coh, _keep = model.lsc.build(_Zt[:, CAND80])
        _cols, _kJ = CAND80[_keep], K80[CAND80][_keep].astype(np.float64)
        _ka = K80.astype(np.float64)
        _on, _fit = E80.lsc_apply_np(_Zv, _cols, _kJ, _ref[_keep], _ka, 256, 83.0)
        model.eval()
        with torch.no_grad():
            _ot = model.lsc(torch.as_tensor(_Zv, device=DEV)).cpu().numpy()
        model.train()
        _rel = np.abs(_ot - _on).max(1) / np.abs(_on).max(1)
        _c80["lsc"] = dict(model.lsc.info, torch_vs_numpy_share=float(np.mean(_rel <= 1e-6)), torch_vs_numpy_max=float(_rel.max()))
        _P = E80.leg(np.clip(_ka / 83.0, -1, 1))
        _H0 = np.exp(1j * (0.3 * _P[:, 2] - 0.2 * _P[:, 4] + 1.1 - 2 * np.pi * 2.0 * _ka / 256))
        _o2, _ = E80.lsc_apply_np(_Zv * _H0, _cols, _kJ, _ref[_keep], _ka, 256, 83.0)
        _c80["lsc"]["equivariant_share"] = float(np.mean(np.abs(_o2 - _on).max(1) / np.abs(_on).max(1) <= 1e-6))
        _, _f2 = E80.lsc_apply_np(_on, _cols, _kJ, _ref[_keep], _ka, 256, 83.0)
        _c80["lsc"]["residual_coef_median"] = float(np.median(np.abs(np.concatenate([_f2[2][:, 1:], _f2[3][:, 1:]], 1)).max(1)))
        _c80["lsc"]["tau_pct"] = [float(np.percentile(_fit[0], q_)) for q_ in (0, 5, 50, 95, 100)]
        _c80["lsc"]["fit_bins"] = [int(v_) for v_ in _kJ]
        log(f"exp80 M1 self-check (torch vs numpy <= 1e-6 for >= 99 %; fit bins >= 100; equivariant share >= 0.95; residual median <= 0.05): {_c80['lsc']}")
        assert _c80["lsc"]["torch_vs_numpy_share"] >= 0.99, "exp80: M1 torch differs from numpy: stop"
        assert _c80["lsc"]["n_fit"] >= 100, "exp80: too few fit bins: stop"
        assert _c80["lsc"]["equivariant_share"] >= 0.95, "exp80: M1 not equivariant: stop"
        assert _c80["lsc"]["residual_coef_median"] <= 0.05, "exp80: M1 leaves low-order structure: stop"
        _Zv = _on
    if a.lsc_amp:   # amendment 19:33: M1a self-checks (registered)
        _ix = np.linspace(0, len(x_tr) - 1, min(20000, len(x_tr))).astype(int)
        _xt = x_tr[_ix].astype(np.float64)
        _Zt = np.fft.fftshift(np.fft.fft(_xt[:, 0] + 1j * _xt[:, 1], axis=1), axes=1) / 16.0
        _w = model.lsc.build(_Zt[:, CAND80])
        _ka = K80.astype(np.float64)
        _kJ = _ka[CAND80]
        _on, _b = E80.lsc_amp_apply_np(_Zv, CAND80, _kJ, _w, _ka, 83.0)
        model.eval()
        with torch.no_grad():
            _ot = model.lsc(torch.as_tensor(_Zv, device=DEV)).cpu().numpy()
        model.train()
        _rel = np.abs(_ot - _on).max(1) / np.abs(_on).max(1)
        _P = E80.leg(np.clip(_ka / 83.0, -1, 1))
        _o2, _ = E80.lsc_amp_apply_np(_Zv * np.exp(0.1 * _P[:, 1] - 0.08 * _P[:, 2] + 0.05 * _P[:, 3]), CAND80, _kJ, _w, _ka, 83.0)
        _, _b2 = E80.lsc_amp_apply_np(_on, CAND80, _kJ, _w, _ka, 83.0)
        _c80["lsc_amp"] = dict(model.lsc.info, torch_vs_numpy_share=float(np.mean(_rel <= 1e-6)), torch_vs_numpy_max=float(_rel.max()),
                               invariant_share=float(np.mean(np.abs(_o2 - _on).max(1) / np.abs(_on).max(1) <= 1e-6)),
                               phase_change=float(np.abs(np.angle(_on / np.where(np.abs(_Zv) > 0, _Zv, 1))).max()),
                               residual_coef_median=float(np.median(np.abs(_b2[:, 1:]).max(1))),
                               coef_pct_P1_4=[[float(np.percentile(np.abs(_b[:, j]), q_)) for q_ in (10, 50, 90)] for j in range(1, 5)])
        log(f"exp80 M1a self-check (torch vs numpy >= 99 %; 167 bins, finite weights; invariant share >= 0.99; phase <= 1e-9; residual <= 1e-6): {_c80['lsc_amp']}")
        assert _c80["lsc_amp"]["torch_vs_numpy_share"] >= 0.99, "exp80: M1a torch differs from numpy: stop"
        assert _c80["lsc_amp"]["n_fit"] == 167 and _c80["lsc_amp"]["weights_finite"], "exp80: M1a fit bins or weights wrong: stop"
        assert _c80["lsc_amp"]["invariant_share"] >= 0.99, "exp80: M1a not invariant to an amplitude response: stop"
        assert _c80["lsc_amp"]["phase_change"] <= 1e-9, "exp80: M1a changes the phase: stop"
        assert _c80["lsc_amp"]["residual_coef_median"] <= 1e-6, "exp80: M1a not idempotent: stop"
        _Zv = _on
    if a.arm == "P":
        model.keep_branches = (a.orbit_loss != "none") or (a.orbit_sd > 0)
        _Zg = torch.as_tensor(_Zv[:16], device=DEV)
        _g, _s = model.orb.fixed(16, DEV)
        with torch.no_grad():
            _ph = model.orb.phases(_Zg, _g, _s).cpu().numpy()
        _mx = 0.0
        for _i in range(16):
            for _b in range(model.orb.kc):
                _pn, _ = E80.tph_phase_np(K80.astype(np.float64), 256, model.orb.eval_g[_b], float(model.orb.eval_s[_b]), np.abs(_Zv[_i]) ** 2)
                _mx = max(_mx, float(np.abs(_ph[_i, _b] - _pn).max()))
        _xs16 = torch.from_numpy(np.ascontiguousarray(xs[:16])).to(DEV)
        _dz = dict(ds=torch.zeros(16, model.cfo.kc, dtype=torch.float64, device=DEV)) if isinstance(model, TinyPQ) else {}   # experiment 82: M2's checks with the CFO offsets at 0
        model.eval()
        with torch.no_grad():
            _S = model.copies(_xs16, **_dz)
            _mag = float(((_S[:, 1:, 0] ** 2 + _S[:, 1:, 1] ** 2).sqrt() - (_S[:, :1, 0] ** 2 + _S[:, :1, 1] ** 2).sqrt()).abs().max()
                         / (_S[:, :1, 0] ** 2 + _S[:, :1, 1] ** 2).sqrt().max())
            _z0 = (torch.zeros(16, model.orb.kc, 3, dtype=torch.float64, device=DEV), torch.zeros(16, model.orb.kc, dtype=torch.float64, device=DEV))
            _S0 = model.copies(_xs16, _z0, **_dz)
            _h9 = model.body(_S0.reshape(-1, 2, 256)).reshape(16, -1, a.d_model).mean(1)
            _h1 = model.body(_S0[:, 0])
            _eq0 = float((_h9 - _h1).abs().max())
        model.train()
        _c80["orbit"] = dict(copies=int(a.phs_k), smin=a.phs_min, smax=a.phs_max, phase_vs_numpy=_mx, magnitude_change=_mag,
                             zero_strength_vs_single=_eq0, eval_g=model.orb.eval_g.tolist(), eval_s=model.orb.eval_s.tolist())
        log(f"exp80 M2 self-check (phases vs numpy <= 1e-9; magnitude <= 1e-6 in float32; |s| = 0 equals one pass <= 1e-4): {_c80['orbit']}")
        assert _mx <= 1e-9, "exp80: M2 phases differ from numpy: stop"
        assert _mag <= 1e-6, "exp80: M2 changes the magnitude: stop"
        assert _eq0 <= 1e-4, "exp80: M2 with zero strength differs from one pass: stop"
    chk["exp80"] = _c80
if a.arm == "Q" or a.cfo_sd:   # experiment 82: M3 self-checks (registered; no torch random numbers drawn)
    model.keep_branches = a.orbit_loss != "none"
    _c82 = dict(params=int(n_par), params_T=int(chk["params"]["T"]), sd=float(a.cfo_sd), copies=int(a.phs_k),
                with_m2=bool(model.use_phase), eval_offsets=[float(v_) for v_ in model.cfo.eval_d])
    assert n_par == chk["params"]["T"], "experiment 82: parameter count differs from arm T: stop"
    _pt = model.cfo.phase(torch.as_tensor(model.cfo.eval_d, device=DEV, dtype=torch.float64)[None])[0].cpu().numpy()
    _c82["phase_vs_numpy"] = float(np.abs(_pt - E82.cfo_phase_np(model.cfo.eval_d)).max())
    _xs16 = torch.from_numpy(np.ascontiguousarray(xs[:16])).to(DEV)
    _z16 = torch.complex(_xs16[:, 0].double(), _xs16[:, 1].double())
    _zc = _z16[:, None, :] * torch.exp(1j * model.cfo.phase(model.cfo.fixed(16, DEV)))
    _c82["magnitude_change"] = float((_zc.abs() - _z16.abs()[:, None]).abs().max() / _z16.abs().max())
    _zn = E82.cfo_apply_np(_z16.cpu().numpy(), np.tile(model.cfo.eval_d, (16, 1)))
    _c82["copies_vs_numpy"] = float(np.abs(_zc.cpu().numpy() - _zn).max() / np.abs(_zn).max())
    model.eval()
    with torch.no_grad():
        _zero = dict(ds=torch.zeros(16, model.cfo.kc, dtype=torch.float64, device=DEV))
        if model.use_phase:
            _zero["gs"] = (torch.zeros(16, model.orb.kc, 3, dtype=torch.float64, device=DEV),
                           torch.zeros(16, model.orb.kc, dtype=torch.float64, device=DEV))
        _S0 = model.copies(_xs16, **_zero)
        _h9 = model.body(_S0.reshape(-1, 2, 256)).reshape(16, -1, a.d_model).mean(1)
        _h1 = model.body(_S0[:, 0])
        _c82["zero_sd_vs_single"] = float((_h9 - _h1).abs().max())
        _x256 = torch.from_numpy(np.ascontiguousarray(xs[:256])).to(DEV)
        _z256 = torch.complex(_x256[:, 0].double(), _x256[:, 1].double())
        _zs = _z256 * torch.exp(1j * model.cfo.phase(torch.full((256, 1), 1e4, dtype=torch.float64, device=DEV))[:, 0])
        _dk = ((frontend(torch.stack([_zs.real, _zs.imag], 1).float(), "B")[1][:, 0].double()
                - frontend(_x256, "B")[1][:, 0].double()) * 20).cpu().numpy()
    model.train()
    _c82["unit_check_10kHz"] = dict(share_within_0p01=float(np.mean(np.abs(_dk - 10.0) <= 0.01)), median=float(np.median(_dk)),
                                    pct_5_95=[float(np.percentile(_dk, 5)), float(np.percentile(_dk, 95))])
    log(f"exp82 M3 self-check (phase vs numpy <= 1e-9; magnitude <= 1e-9; copies vs numpy <= 1e-9; zero offsets equal one pass "
        f"<= 1e-4; +10 kHz moves the front-end CFO by 10 +- 0.01 kHz for >= 95 %): {_c82}")
    assert _c82["phase_vs_numpy"] <= 1e-9, "exp82: M3 phases differ from numpy: stop"
    assert _c82["magnitude_change"] <= 1e-9, "exp82: M3 changes the time-domain magnitude: stop"
    assert _c82["copies_vs_numpy"] <= 1e-9, "exp82: M3 copies differ from numpy: stop"
    assert _c82["zero_sd_vs_single"] <= 1e-4, "exp82: M3 with zero offsets differs from one pass: stop"
    assert _c82["unit_check_10kHz"]["share_within_0p01"] >= 0.95, "exp82: M3 offset units or sign wrong: stop"
    chk["exp82"] = _c82
if a.wsc:   # experiment 84: M5 self-checks (registered 17:02, check 2 amended 17:1x; no torch random numbers drawn)
    _c84 = dict(params=int(n_par), params_T=int(chk["params"]["T"]), extra=int(n_par - chk["params"]["T"]), kw=WSC_KW)
    _c84["extra_share"] = _c84["extra"] / _c84["params_T"]
    _xv = np.ascontiguousarray(xs[:256]).astype(np.float64)
    _zv = _xv[:, 0] + 1j * _xv[:, 1]
    _fn, _rn = E84.wsc_tokens_np(_zv, eps=a.wsc_eps)
    with torch.no_grad():
        _ft, _rt = model.wsc.tokens(torch.from_numpy(_xv).to(DEV))
    _ft, _rt = _ft.cpu().numpy(), _rt.cpu().numpy()
    _c84["tokens_vs_numpy"] = float(np.abs(_ft - _fn).max() / np.abs(_fn).max())
    _c84["r20_vs_numpy"] = float(np.abs(_rt - _rn).max())
    _H = np.exp(1j * np.random.RandomState(84).uniform(-np.pi, np.pi, 20))   # all-pass response (check 2 as amended)
    _zf = E84.periodic_filter_np(_zv, _H)
    with torch.no_grad():
        _ff, _ = model.wsc.tokens(torch.from_numpy(np.stack([_zf.real, _zf.imag], 1)).to(DEV))
    _c84["allpass_invariance"] = float(np.abs(_ff.cpu().numpy()[..., :40] - _ft[..., :40]).max() / np.abs(_ft[..., :40]).max())
    _Hm = _H * np.random.RandomState(85).uniform(0.5, 2.0, 20)               # report only: a response with |H| != 1
    _fm, _ = E84.wsc_tokens_np(E84.periodic_filter_np(_zv, _Hm), eps=a.wsc_eps)
    _tb = np.r_[1:7, 14:20]
    _c84["general_response_tone_change_rel"] = float(np.abs(_fm[..., _tb] - _fn[..., _tb]).max() / np.abs(_fn[..., _tb]).max())
    model.eval()
    with torch.no_grad():
        _xg = torch.from_numpy(np.ascontiguousarray(xs[:64])).to(DEV)
        _o1 = model(_xg)[1]
        _w = model.wsc(_xg)
    model.train()
    _c84["gamma0_branch_maxabs"] = float(_w.abs().max())
    _c84["output_finite"] = bool(torch.isfinite(_o1).all())
    log(f"exp84 M5 self-check (tokens vs numpy <= 1e-9; r20 <= 1e-9; all-pass invariance <= 1e-9; gamma = 0 -> branch exactly 0, "
        f"output finite; extra params <= 10 %): {_c84}")
    assert _c84["tokens_vs_numpy"] <= 1e-9 and _c84["r20_vs_numpy"] <= 1e-9, "exp84: M5 tokens differ from numpy: stop"
    assert _c84["allpass_invariance"] <= 1e-9, "exp84: M5 tokens not invariant to an all-pass response: stop"
    assert _c84["gamma0_branch_maxabs"] == 0.0 and _c84["output_finite"], "exp84: M5 not neutral at gamma = 0: stop"
    assert _c84["extra_share"] <= 0.10, "exp84: M5 too large: stop"
    chk["exp84"] = _c84
if a.cfob:   # experiment 102: M6 self-checks (registered); the branch's generator is reset afterwards
    _c102 = dict(params=int(n_par), params_T=int(chk["params"]["T"]), extra=int(n_par - chk["params"]["T"]),
                 calibration=dict(mu_p=CFOB_CAL["mu_p"], sig_p=CFOB_CAL["sig_p"], s_b=CFOB_CAL["s_b"].tolist(),
                                  sig_b=CFOB_CAL["sig_b"].tolist()),
                 drift=CFOB_DRIFT, hierarchical=CFOB_HIER, eval_drifts=model.cfob.eval_d.cpu().numpy().tolist())
    _c102["extra_share"] = _c102["extra"] / _c102["params_T"]
    _xv = np.ascontiguousarray(xs).astype(np.float64)
    _zv = _xv[:, 0] + 1j * _xv[:, 1]
    _wn, _sn = CS.feats(_zv)
    _ln, _wun = CS.lam_and_w(_wn, _sn, CFOB_CAL)
    _lrn = _ln if CFOB_G is None else CFOB_G / (CFOB_G + np.interp(_sn, CFOB_CAL["s_b"], CFOB_CAL["sig_b"]) ** 2)   # experiment 109
    _wrn = CFOB_CAL["mu_p"] + _lrn * (_wn - CFOB_CAL["mu_p"])   # the CFO the window is derotated by (= _wun without --cfob_cov)
    assert CFOB_G is not None or np.array_equal(_wrn, _wun), "experiment 109: removal differs from M6's without --cfob_cov: stop"
    _c102["exp109"] = dict(mode=a.cfob_cov, G=CFOB_G, K=len(rx_train), h=(CFOB.h_of_k(len(rx_train)) if a.cfob_cov == "auto" else None),
                           h1=CFOB.h_of_k(1), lam_rm_pct_1_10_50_90=[float(np.percentile(_lrn, q_)) for q_ in (1, 10, 50, 90)])
    assert abs(_c102["exp109"]["h1"] - 2) <= 1e-3, "experiment 109: h(1) is not 2: stop"
    _zdn = CS.derotate(_zv, _wrn)
    model.eval()
    with torch.no_grad():
        _xdt, _ut, _lt, _wt, _stt = model.cfob.front(torch.from_numpy(np.ascontiguousarray(xs)).to(DEV))
    _c102["w_vs_numpy"] = float(np.abs(_wt.cpu().numpy() - _wn).max())
    _c102["s_vs_numpy"] = float(np.abs(_stt.cpu().numpy() - _sn).max())
    _c102["lam_vs_numpy"] = float(np.abs(_lt.cpu().numpy() - _ln).max())
    _c102["u_vs_numpy"] = float(np.abs(_ut.cpu().numpy() - (_wun - CFOB_CAL["mu_p"]) / CFOB_CAL["sig_p"]).max())
    _c102["derot_vs_numpy"] = float(np.abs(_xdt.double().cpu().numpy() - np.stack([_zdn.real, _zdn.imag], 1)).max() / np.abs(_zdn).max())
    _w2n, _ = CS.feats(_zdn)
    _okn = _sn >= 3
    _c102["derot_check_share"] = float(np.mean(np.abs(_w2n - (_wn - _wrn))[_okn] <= 0.2)) if _okn.any() else 1.0
    _c102["lam_pct_1_10_50_90"] = [float(np.percentile(_ln, q_)) for q_ in (1, 10, 50, 90)]
    _rng_after = torch.get_rng_state()
    torch.set_rng_state(_rng_m)
    _ref = (TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if a.arm == "T"
            else TinyP(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, None, a.phs_min, a.phs_max, a.phs_k, a.seed)).to(DEV).eval()
    torch.set_rng_state(_rng_after)
    _xd32 = torch.from_numpy(np.stack([_zdn.real, _zdn.imag], 1).astype(np.float32)[:512]).to(DEV)
    with torch.no_grad():
        _c102["init_vs_backbone"] = float((model(torch.from_numpy(np.ascontiguousarray(xs[:512])).to(DEV))[1] - _ref(_xd32)[1]).abs().max())
    del _ref, _xd32
    model.train()
    _g0 = torch.get_rng_state()
    _g0c = torch.cuda.get_rng_state_all() if DEV == "cuda" else None
    with torch.no_grad():
        _fa, _fb = model.cfob(_ut[:64], _lt[:64])
    _c102["global_rng_untouched"] = bool(torch.equal(_g0, torch.get_rng_state()) and (
        _g0c is None or all(torch.equal(p_, q_) for p_, q_ in zip(_g0c, torch.cuda.get_rng_state_all()))))
    _c102["film_init_maxabs"] = float(max(float(_fa.abs().max()), float(_fb.abs().max())))
    if CFOB_TAIL:   # experiment 103: the tail replaces about eps of the windows (report; 4096 draws)
        with torch.no_grad():
            _uu = torch.zeros(4096, dtype=torch.float64, device=DEV)
            model.cfob(_uu, torch.ones(4096, dtype=torch.float64, device=DEV))
        _c102["tail_eps"], _c102["tail_share_4096"] = CFOB_TAIL, model.cfob.last_tail_share
        assert abs(_c102["tail_share_4096"] - CFOB_TAIL) <= 0.02, "exp103: tail share far from eps: stop"
    model.cfob.gen = None   # the branch's training stream starts from its seed
    log(f"exp102 M6 self-check (w, s vs numpy <= 1e-6; lam, u <= 1e-9; derotation vs numpy <= 1e-6; re-estimated CFO = w - w_used "
        f"within 0.2 kHz for >= 99 % of s >= 3; initial output = backbone on numpy-derotated windows <= 1e-4; FiLM 0 at init; "
        f"global RNG untouched; extra params <= 10 %): {_c102}")
    assert _c102["w_vs_numpy"] <= 1e-6 and _c102["s_vs_numpy"] <= 1e-6, "exp102: front-end CFO / SNR differ from numpy: stop"
    assert _c102["lam_vs_numpy"] <= 1e-9 and _c102["u_vs_numpy"] <= 1e-9, "exp102: shrinkage differs from numpy: stop"
    assert _c102["derot_vs_numpy"] <= 1e-6, "exp102: derotation differs from numpy: stop"
    assert _c102["derot_check_share"] >= 0.99, "exp102: derotation does not remove w_used: stop"
    assert _c102["init_vs_backbone"] <= 1e-4, "exp102: M6 not neutral at initialisation: stop"
    assert _c102["film_init_maxabs"] == 0.0 and _c102["global_rng_untouched"], "exp102: FiLM not 0 or global RNG moved: stop"
    assert _c102["extra_share"] <= 0.10, "exp102: M6 too large: stop"
    chk["exp102"] = _c102
if a.rel_embed:   # experiment 55 TR self-check: same initial output as arm T built from the same RNG state
    assert a.arm == "T", "--rel_embed is for arm T only"
    _rng_after = torch.get_rng_state()
    torch.set_rng_state(_rng_m)
    _ref = TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX).to(DEV).eval()
    torch.set_rng_state(_rng_after)
    model.eval()
    with torch.no_grad():
        _xg = torch.from_numpy(xs).to(DEV)
        _e = model.rel_in(rawspec(_xg))
        chk["rel_init"] = dict(max_diff=float((model(_xg)[1] - _ref(_xg)[1]).abs().max()),
                               extra_params=int(n_par - sum(q.numel() for q in _ref.parameters())),
                               e_min=float(_e.min()), e_median=float(_e.median()), e_max=float(_e.max()))
    model.train()
    del _ref
    log(f"self-check reliability input (initial output = arm T's, <= 1e-6; 2176 extra parameters): {chk['rel_init']}")
    assert chk["rel_init"]["max_diff"] <= 1e-6 and chk["rel_init"]["extra_params"] == 2176, "reliability-input self-check failed: stop"
log(f"{type(model).__name__} arm {a.arm} classes {TX} shift_aug {a.shift_aug} warmup {a.warmup}: {n_par} parameters, torch {torch.__version__}, device {DEV}, threads {torch.get_num_threads()}")
if a.arm == "E":   # experiment 57 self-checks (registered): parameter count; tokens move with a zero-padded shift
    import copy  # noqa: E402
    _d, _nt = a.d_model, 256 - a.tok_kernel + 1
    _exp = ((2 * a.tok_kernel * _d + _d) + 1 + 2 * _d + (_d * TX + TX)
            + a.layers * (4 * _d + (3 * _d * _d + 3 * _d) + (_d * _d + _d) + a.heads * (2 * _nt - 1) + (_d * a.ff + a.ff) + (a.ff * _d + _d)))
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV)
    _xz = torch.zeros_like(_x)
    _xz[:, :, 7:] = _x[:, :, :-7]
    model.eval()
    with torch.no_grad():
        _t0, _t1 = _m64.tokens(_x.double()), _m64.tokens(_xz.double())
        _e64 = float((_t1[:, 7:] - _t0[:, :-7]).abs().max())
        _e32 = float((model.tokens(_xz)[:, 7:] - model.tokens(_x)[:, :-7]).abs().max())
        _edge = float((_t1[:, :7] - _t0[:, :7]).abs().max())
        _lg = float((model(_xz)[1] - model(_x)[1]).abs().max())
    model.train()
    del _m64
    chk["exp57"] = dict(params=int(n_par), params_expected=int(_exp), n_tok=int(_nt), token_shift_maxdiff_f64=_e64,
                        token_shift_maxdiff_f32=_e32, edge_token_maxdiff=_edge, logit_maxdiff_shift7_untrained=_lg)
    log(f"self-check exp57 (parameters as expected, 212059 for the registered ManyRx setting; shifted tokens equal in "
        f"float64, <= 1e-5; float32, edge tokens and untrained logits: report only): {chk['exp57']}")
    assert n_par == _exp, "arm E parameter count differs from the formula: stop"
    assert n_par == 212059 or (a.dataset, _d, a.layers, a.heads, a.ff, a.tok_kernel) != ("ManyRx", 64, 4, 4, 256, 32), \
        "arm E parameter count differs from the registration: stop"
    assert _e64 <= 1e-5, "arm E token shift self-check failed: stop"
if a.arm == "K":   # experiment 58 self-checks (registered)
    import copy  # noqa: E402
    _exp = chk["params"]["T"] + (0 if a.canon in ("fixed", "acorr") else 2 * CANON_C * CANON_L + CANON_C)
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:   # float64 copy: keep the reference attention path
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV).double()
    _N = _x.shape[-1]
    _wrap = lambda d_: torch.remainder(d_ + _N / 2, _N) - _N / 2  # noqa: E731
    model.eval()
    with torch.no_grad():
        _l0 = _m64(_x)[1]
        _t0, _ = _m64.canon(_x)
        _inv = {}
        for _s in (7, -13, 100):
            _xs = torch.roll(_x, _s, -1)
            _inv[str(_s)] = dict(logit=float((_m64(_xs)[1] - _l0).abs().max()), tau=float(_wrap(_m64.canon(_xs)[0] - _t0 - _s).abs().max()))
        _xr = torch.stack([_x[:, 0] * math.cos(1.0) - _x[:, 1] * math.sin(1.0), _x[:, 0] * math.sin(1.0) + _x[:, 1] * math.cos(1.0)], 1)
        _ph = float(_wrap(_m64.canon(_xr)[0] - _t0).abs().max())
        _cs = canon_spec(_x, _t0).cpu().numpy()
        _xn = xs[:256].astype(np.float64)
        _Zn = np.fft.fftshift(np.fft.fft(_xn[:, 0] + 1j * _xn[:, 1], axis=1), axes=1) / 16.0
        _Zc = _Zn * np.exp(2j * np.pi * (np.arange(_N) - _N // 2)[None, :] * _t0.cpu().numpy()[:, None] / _N)
        _cnp = float(np.abs(_cs - np.stack([_Zc.real, _Zc.imag], 1)).max())
        _x32 = torch.from_numpy(xs[:256]).to(DEV)
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - model(_x32)[1]).abs().max())
        _t32, _v32 = model.canon(_x32)
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp58"] = dict(params=int(n_par), params_expected=int(_exp), circular=_inv, phase_tau=_ph, canon_vs_numpy=_cnp,
                        logit_maxdiff_zshift7_untrained=_lz, fastpath_was=_fp_old,
                        vabs_init=dict(min=float(_v32.min()), median=float(_v32.median()), max=float(_v32.max())),
                        tau_init=dict(min=float(_t32.min()), median=float(_t32.median()), max=float(_t32.max())))
    log(f"self-check exp58 (parameters 205347 learned / 204811 fixed; circular shifts: logits and tau <= 1e-6; phase: tau "
        f"<= 1e-6; canonical spectrum vs numpy <= 1e-4; zero-padded shift, |v|, tau: report only): {chk['exp58']}")
    assert n_par == _exp, "arm K parameter count differs from the formula: stop"
    assert n_par == (204811 if a.canon in ("fixed", "acorr") else 205347) or (a.dataset, a.d_model, a.layers, a.heads, a.ff) != ("ManyRx", 64, 4, 4, 256), \
        "arm K parameter count differs from the registration: stop"
    assert all(v_["logit"] <= 1e-6 and v_["tau"] <= 1e-6 for v_ in _inv.values()), "arm K circular-shift invariance failed: stop"
    assert _ph <= 1e-6, "arm K phase invariance of tau failed: stop"
    assert _cnp <= 1e-4, "arm K canonical spectrum differs from numpy: stop"
if a.arm == "K" and a.canon == "acorr":   # experiment 59 registered pre-check: tau follows the packet start
    import resync_eval as rse  # noqa: E402
    import fresh_data2 as fdat  # noqa: E402
    _info = rse.estimate(rse.to_complex(xs).astype(np.complex128), rse.T_REF)
    _cls, _D, _s0 = _info["cls"].astype(int), _info["D"].astype(int), fdat.snr0(xs)
    model.eval()
    with torch.no_grad():
        _tt = np.concatenate([model.canon(torch.from_numpy(np.ascontiguousarray(xs[i:i + 500])).to(DEV))[0].double().cpu().numpy()
                              for i in range(0, len(xs), 500)])
    model.train()
    _al = (_cls == 0) & (_s0 >= 10)
    _sel = _al | ((_cls == 1) & (_D > 0) & (_s0 >= 10))
    _mu = np.angle(np.exp(2j * np.pi * _tt[_al] / 256).mean()) * 256 / (2 * np.pi)
    _dd = (_tt - _mu + 128) % 256 - 128
    _corr = float(np.corrcoef(_dd[_sel], _D[_sel])[0, 1])
    _slope = float(np.polyfit(_D[_sel], _dd[_sel], 1)[0])
    chk["exp59_track"] = dict(n_aligned=int(_al.sum()), n_late=int((_sel & ~_al).sum()), corr=_corr, slope=_slope,
                              spread_aligned_p90=float(np.percentile(np.abs(_dd[_al]), 90)))
    log(f"self-check exp59 tracking (corr >= 0.8, slope in [0.8, 1.25]): {chk['exp59_track']}")
    assert _corr >= 0.8 and 0.8 <= _slope <= 1.25, "arm K acorr: tau does not follow the packet start: stop"
if a.arm == "S":   # experiment 60 self-checks (registered)
    import copy  # noqa: E402
    _exp = chk["params"]["T"] + {"lin": 2 * a.ref_taps, "sym": 2 * (a.ref_taps // 2), "mag": 0}[a.ref]
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:   # float64 copy: keep the reference attention path
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV).double()
    model.eval()
    with torch.no_grad():
        _l0 = _m64(_x)[1]
        _xr = torch.stack([_x[:, 0] * math.cos(1.0) - _x[:, 1] * math.sin(1.0), _x[:, 0] * math.sin(1.0) + _x[:, 1] * math.cos(1.0)], 1)
        _ph = float((_m64(_xr)[1] - _l0).abs().max())
        _circ = {str(_s): float((_m64(torch.roll(_x, _s, -1))[1] - _l0).abs().max()) for _s in (7, -13, 100)}
        _y = _m64.ref(spec_keep(_x)).cpu().numpy()
        _xn = xs[:256].astype(np.float64)
        _Zn = np.fft.fftshift(np.fft.fft(_xn[:, 0] + 1j * _xn[:, 1], axis=1), axes=1) / 16.0
        if a.ref == "mag":
            _Yn = np.sqrt(np.abs(_Zn) ** 2 + 1e-12) + 0j
        elif a.ref == "lin":
            _v = _m64.ref.v.detach().cpu().numpy()
            _vc = _v[0, 0] + 1j * _v[1, 0]
            _p = a.ref_taps // 2
            _Zp = np.pad(_Zn, ((0, 0), (_p, _p)))
            _Rn = sum(_vc[m_] * _Zp[:, m_:m_ + 256] for m_ in range(a.ref_taps))
            _Yn = _Zn * np.conj(_Rn) / np.sqrt(np.abs(_Rn) ** 2 + REF_EPS_LIN)
        else:
            _w = _m64.ref.w.detach().cpu().numpy()
            _wc = _w[0] + 1j * _w[1]
            _Qn = sum(_wc[m_ - 1] * np.roll(_Zn, -m_, -1) * np.roll(_Zn, m_, -1) for m_ in range(1, a.ref_taps // 2 + 1))
            _Yn = _Zn ** 2 * np.conj(_Qn) / np.sqrt(np.abs(_Zn) ** 2 * np.abs(_Qn) ** 2 + REF_EPS_SYM)
        _cnp = float(np.abs(_y - np.stack([_Yn.real, _Yn.imag], 1)).max())
        _x32 = torch.from_numpy(xs[:256]).to(DEV)
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - model(_x32)[1]).abs().max())
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp60"] = dict(ref=a.ref, params=int(n_par), params_expected=int(_exp), phase_logit=_ph, circular_logit=_circ,
                        ref_vs_numpy=_cnp, logit_maxdiff_zshift7_untrained=_lz)
    log(f"self-check exp60 (parameters lin 204821 / sym 204815 / mag 204811; phase: logits <= 1e-6; circular shifts: logits "
        f"<= 1e-6 for sym and mag, lin report only; Y vs numpy <= 1e-4; zero-padded shift: report only): {chk['exp60']}")
    assert n_par == _exp, "arm S parameter count differs from the formula: stop"
    assert n_par == {"lin": 204821, "sym": 204815, "mag": 204811}[a.ref] or (a.dataset, a.d_model, a.layers, a.heads, a.ff, a.ref_taps) != ("ManyRx", 64, 4, 4, 256, 5), \
        "arm S parameter count differs from the registration: stop"
    assert _ph <= 1e-6, "arm S carrier-phase invariance failed: stop"
    assert a.ref == "lin" or all(v_ <= 1e-6 for v_ in _circ.values()), "arm S circular-shift invariance failed: stop"
    assert _cnp <= 1e-4, "arm S reference layer differs from numpy: stop"
def _leg(n):   # experiment 73: Legendre P1..P4 and their derivatives on u = 2 k / n (k signed bin)
    u = 2.0 * (np.fft.fftfreq(n) * n) / n
    P = np.stack([u, (3 * u ** 2 - 1) / 2, (5 * u ** 3 - 3 * u) / 2, (35 * u ** 4 - 30 * u ** 2 + 3) / 8], 1)
    dP = np.stack([np.ones_like(u), 3 * u, (15 * u ** 2 - 3) / 2, (35 * u ** 3 - 15 * u) / 2], 1)
    return P, dP


def pert_phs(Zi, s_, rng):
    """experiment 73: random smooth all-pass. Phase -A f(u), f = Gaussian-weighted P2..P4, mean removed, unit RMS over the
    bins; A = 0.46832 |s| rad (the RMS of quad's phase at the same |s|). The energy-weighted mean group delay is removed with a
    linear phase, so the window does not move. Returns the new spectrum and the group delay (samples) of every bin."""
    n = len(Zi)
    P, dP = _leg(n)
    g = rng.randn(3)
    f = P[:, 1:] @ g
    fm = f.mean()
    nrm = np.sqrt(((f - fm) ** 2).mean())
    A = 0.46832 * abs(s_)
    tau = (A / np.pi) * (dP[:, 1:] @ g) / nrm            # group delay of exp(-j A f): -(n / 2 pi) d phase / dk
    Pi = np.abs(Zi) ** 2
    tbar = float((Pi * tau).sum() / max(Pi.sum(), 1e-30))
    k = np.fft.fftfreq(n) * n
    return Zi * np.exp(1j * (-A * (f - fm) / nrm + 2 * np.pi * k * tbar / n)), tau - tbar


def pert_mag(Zi, rng, db):
    """experiment 73: random smooth gain. 20 log10 |H| = db x h(u), h = Gaussian-weighted P1..P4, mean removed, unit RMS over
    the bins (so the RMS gain ripple is db dB); |H| real and positive: the phase is unchanged. Returns the new spectrum and
    the gain in dB of every bin."""
    n = len(Zi)
    P, _ = _leg(n)
    h = P @ rng.randn(4)
    h = (h - h.mean()) / np.sqrt(((h - h.mean()) ** 2).mean())
    return Zi * 10 ** (db * h / 20), db * h


if a.arm == "C" or a.awgn:   # experiment 77 self-checks (registered)
    _c = {}
    if a.arm == "C":
        _x = torch.from_numpy(np.ascontiguousarray(xs[:64])).float()
        _z = torch.complex(_x[:, 0].double(), _x[:, 1].double()) * complex(0.7 * math.cos(1.1), 0.7 * math.sin(1.1))
        _xg = torch.stack([_z.real, _z.imag], 1).float()
        _f0, _f1 = cis_feat(_x, a.cis_win), cis_feat(_xg, a.cis_win)
        _c["gain_invariance"] = float((_f1 - _f0).abs().max())
        _c["tokens"] = list(_f0.shape[1:])
    if a.awgn:
        _x = np.ascontiguousarray(xs[:64]).astype(np.float64)
        _p0 = (_x ** 2).sum((1, 2)) / _x.shape[-1]
        _nz = np.random.RandomState(77).randn(*_x.shape) * np.sqrt(_p0 / 10 ** (10 / 10) / 2)[:, None, None]
        _c["awgn_snr_db_at_10"] = float(np.mean(10 * np.log10(_p0 / ((_nz ** 2).sum((1, 2)) / _x.shape[-1]))))
    chk["exp77"] = _c
    log(f"self-check exp77: {_c}")
    assert a.arm != "C" or _c["gain_invariance"] <= 1e-3, "exp77: CIS changes under a complex gain: stop"
    assert not a.awgn or abs(_c["awgn_snr_db_at_10"] - 10) <= 0.5, "exp77: AWGN level wrong: stop"
if a.shift_aug and a.shift_mode in ("phs", "mag"):   # experiment 73 self-checks (registered)
    _rng = np.random.RandomState(73)
    _Z = np.fft.fft(xs[:64, 0].astype(np.float64) + 1j * xs[:64, 1].astype(np.float64), axis=1)
    _nq = _Z.shape[1]
    _o = np.argsort(np.fft.fftfreq(_nq))
    _res = dict(mean_group_delay_within_1=[], num_vs_formula=[], mag_change=[], phase_change=[], rms_db=[])
    for _j in range(len(_Z)):
        _P = np.abs(_Z[_j]) ** 2
        if a.shift_mode == "phs":
            _Zp, _tau = pert_phs(_Z[_j], 20, _rng)
            _res["mean_group_delay_within_1"].append(abs(float((_P * _tau).sum() / _P.sum())) <= 1)
            _phd = np.unwrap(np.angle(_Zp / np.where(np.abs(_Z[_j]) > 0, _Z[_j], 1))[_o])
            _num = -(_nq / (2 * np.pi)) * np.diff(_phd)                       # numerical group delay between sorted bins
            _res["num_vs_formula"].append(float(np.abs(_num - 0.5 * (_tau[_o][1:] + _tau[_o][:-1])).max()))
            _res["mag_change"].append(float(np.abs(np.abs(_Zp) - np.abs(_Z[_j])).max() / np.abs(_Z[_j]).max()))
        else:
            _Zp, _hdb = pert_mag(_Z[_j], _rng, a.mag_db)
            _ok = np.abs(_Z[_j]) > 1e-9 * np.abs(_Z[_j]).max()
            _res["phase_change"].append(float(np.abs(np.angle(_Zp[_ok] / _Z[_j][_ok])).max()))
            _res["rms_db"].append(float(np.sqrt((_hdb ** 2).mean())))
    chk["exp73"] = {k_: (float(np.mean(v_)) if k_ == "mean_group_delay_within_1" else float(np.max(np.abs(np.array(v_) - (a.mag_db if k_ == "rms_db" else 0)))))
                    for k_, v_ in _res.items() if v_}
    log(f"self-check exp73 ({a.shift_mode}): {chk['exp73']}")
    if a.shift_mode == "phs":
        assert chk["exp73"]["mean_group_delay_within_1"] >= 0.9, "exp73: the all-pass moves the window: stop"
        assert chk["exp73"]["num_vs_formula"] <= 0.5, "exp73: group delay formula differs from the numerical one: stop"
        assert chk["exp73"]["mag_change"] <= 1e-9, "exp73: the all-pass changes the magnitude: stop"
    else:
        assert chk["exp73"]["phase_change"] <= 1e-9, "exp73: the gain changes the phase: stop"
        assert chk["exp73"]["rms_db"] <= 1e-6, "exp73: RMS gain ripple differs from --mag_db: stop"
if a.shift_aug and a.shift_mode == "quad":   # experiment 68 self-check (registered): dispersion keeps the window in place
    _z = xs[:64, 0].astype(np.float64) + 1j * xs[:64, 1].astype(np.float64)
    _nq = _z.shape[-1]
    _k = np.fft.fftfreq(_nq) * _nq
    _Z = np.fft.fft(_z, axis=1)
    _P = np.abs(_Z) ** 2
    _kc = (_P * _k).sum(1, keepdims=True) / _P.sum(1, keepdims=True)
    _zq = np.fft.ifft(_Z * np.exp(-2j * np.pi * 20 * (_k - _kc) ** 2 / _nq ** 2), axis=1)
    _gd = (_P * (2 * 20 * (_k - _kc) / _nq)).sum(1) / _P.sum(1)   # energy-weighted mean group delay (samples)
    _lag0 = float(np.mean(np.abs(np.fft.ifft(np.fft.fft(_zq, axis=1) * np.conj(_Z), axis=1)).argmax(1) == 0))
    chk["exp68_quad"] = dict(mean_group_delay_within_1=float(np.mean(np.abs(_gd) <= 1)), mean_abs_group_delay=float(np.abs(_gd).mean()),
                             xcorr_lag0_share_logged_only=_lag0)
    log(f"self-check exp68 (dispersion keeps the window in place: |mean group delay| <= 1 sample for >= 90 % of windows): {chk['exp68_quad']}")
    assert chk["exp68_quad"]["mean_group_delay_within_1"] >= 0.9, "exp68: the dispersion moves the window: stop"
if a.arm == "O":   # experiment 61 self-checks (registered)
    import copy  # noqa: E402
    assert list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step))[-1] == a.orbit_max, "orbit set must be symmetric"
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:64]).to(DEV).double()
    model.eval()
    with torch.no_grad():
        _h = _m64(_x)[0]
        _ref = torch.stack([_m64.body(spec_keep(torch.roll(_x, int(_s), -1))) for _s in _m64.shifts.tolist()]).mean(0)
        _eq = float((_h - _ref).abs().max())
        _x32 = torch.from_numpy(xs[:64]).to(DEV)
        _l0 = model(_x32)[1]
        _lc = float((model(torch.roll(_x32, 7, -1))[1] - _l0).abs().max())
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - _l0).abs().max())
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp61"] = dict(params=int(n_par), n_shifts=int(model.shifts.numel()), orbit_vs_rolled_f64=_eq,
                        logit_maxdiff_circ7_untrained=_lc, logit_maxdiff_zshift7_untrained=_lz)
    log(f"self-check exp61 (parameters 204811 on ManyRx; orbit vs truly rolled windows <= 1e-6; shift 7: report only): {chk['exp61']}")
    assert n_par == chk["params"]["T"] + (a.d_model + 1 if a.orbit_weight != "none" else 0), "arm O parameter count differs: stop"
    assert _eq <= 1e-6, "arm O orbit implementation differs from rolled windows: stop"
    model.gen = torch.Generator(device=DEV)   # experiment 62 set-up
    model.gen.manual_seed(a.seed + 29)
    model.drop_k, model.keep_branches = a.orbit_drop, a.orbit_loss != "none"
    chk["exp62"] = dict(orbit_loss=a.orbit_loss, orbit_lambda=a.orbit_lambda, orbit_drop=a.orbit_drop, wd=a.wd, label_smooth=a.label_smooth)
    if a.orbit_weight != "none":   # experiment 66 self-checks (registered)
        assert not a.orbit_drop, "--orbit_weight with --orbit_drop: not defined"
        _fp6 = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
        if _fp6 is not None:
            _mha.set_fastpath_enabled(False)
        model.eval()
        with torch.no_grad():
            _x6 = torch.from_numpy(xs[:64]).to(DEV)
            _o6 = model(_x6)[1]
            _w_uni = float((model.last_wts - 1.0 / model.shifts.numel()).abs().max())
            model.wmode = "none"
            _o_ops = model(_x6)[1]
            model.wmode = a.orbit_weight
            _eq_ops = float((_o6 - _o_ops).abs().max()) if a.orbit_weight == "feat" else None
            _psum = float((_o6.exp().sum(1) - 1).abs().max()) if a.orbit_weight == "mix" else None
            _m6 = copy.deepcopy(model).double().eval()
            _g6 = torch.Generator(device="cpu").manual_seed(66)
            _m6.score_w.copy_(torch.randn(a.d_model, generator=_g6, dtype=torch.float64).to(DEV))
            _m6.score_b.fill_(0.3)
            _x6d = _x6.double()
            _m6(_x6d)
            _sc0 = _m6.last_scores.clone()
            _m6(torch.roll(_x6d, a.orbit_step, -1))
            _eqv = float((_m6.last_scores[:, :-1] - _sc0[:, 1:]).abs().max())
            del _m6
        model.train()
        if _fp6 is not None:
            _mha.set_fastpath_enabled(_fp6)
        chk["exp66"] = dict(orbit_weight=a.orbit_weight, params=int(n_par), zero_scores_weight_maxdev=_w_uni, feat_vs_ops=_eq_ops,
                            mix_prob_sum_maxerr=_psum, scores_shift_equivariance=_eqv)
        log(f"self-check exp66 (params {chk['params']['T'] + a.d_model + 1}; uniform weights; feat == OPS <= 1e-6; "
            f"mixture sums to 1 <= 1e-5; scores shift by one slot <= 1e-5): {chk['exp66']}")
        assert _w_uni <= 1e-7, "exp66: zero scores do not give uniform weights: stop"
        assert _eq_ops is None or _eq_ops <= 1e-6, "exp66: feat with zero scores differs from OPS: stop"
        assert _psum is None or _psum <= 1e-5, "exp66: mixture does not sum to 1: stop"
        assert _eqv <= 1e-5, "exp66: scores not shift-equivariant: stop"
    if a.orbit_drop:   # registered check: exactly K branches per row, weights summing to 1; RNG streams untouched
        _gs = model.gen.get_state()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEV == "cuda" else []):
            model.train()
            with torch.no_grad():
                model(torch.from_numpy(xs[:32]).to(DEV))
        model.gen.set_state(_gs)
        _w = model.last_w
        chk["exp62"]["drop_check"] = dict(row_sum_maxerr=float((_w.sum(1) - 1).abs().max()), nonzero=sorted(set((_w > 0).sum(1).tolist())))
        log(f"self-check exp62 drop (rows hold exactly {a.orbit_drop} branches, weights sum to 1): {chk['exp62']['drop_check']}")
        assert chk["exp62"]["drop_check"]["row_sum_maxerr"] <= 1e-6 and chk["exp62"]["drop_check"]["nonzero"] == [a.orbit_drop], "OPD check failed: stop"
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
wpath = os.path.join(a.workdir, "weights", f"{TAG}.pt")


def run_eval(loader):
    model.eval()
    tot, cor, n, n_w = 0.0, 0, 0, 0.0
    with torch.no_grad():
        for xb, yb, sb in loader:
            xb, yb = xb.to(DEV), yb.long().to(DEV)
            out = F.log_softmax(model(xb)[1], 1)
            if a.state_weight:   # TW: model selection on the same state-weighted loss
                wb = W_T[sb.to(DEV)]
                tot += (F.nll_loss(out, yb, reduction="none") * wb).sum().item()
                n_w += wb.sum().item()
            else:
                tot += F.nll_loss(out, yb, reduction="sum").item()
            cor += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot / (n_w if a.state_weight else n), 100.0 * cor / n


SA = {"seen": 0, "shifted": 0, "calls": 0}
SA_RNG = np.random.RandomState(a.seed + 7)


AW_RNG = np.random.RandomState(a.seed + 11)
AW = [float(v) for v in a.awgn.split(",")] if a.awgn else None


def awgn_batch(xb):
    """experiment 77: Shen et al.'s AWGN on every training window: SNR ~ U(lo, hi) dB relative to the window's mean power,
    complex white Gaussian noise, then unit mean power restored (as every --shift_aug mode); own RNG (seed + 11), so the
    other random draws are unchanged"""
    x = xb.numpy().astype(np.float64)
    n = x.shape[-1]
    p0 = (x ** 2).sum((1, 2)) / n
    snr = AW_RNG.uniform(AW[0], AW[1], len(x))
    x = x + AW_RNG.randn(*x.shape) * np.sqrt(p0 / 10 ** (snr / 10) / 2)[:, None, None]
    x = x / np.sqrt((x ** 2).sum((1, 2), keepdims=True) / n)
    return torch.from_numpy(x.astype(np.float32))


def shift_batch(xb):
    """qwen_run_v5's shift_batch, unchanged (experiment 68 adds the quad mode)"""
    x = xb.numpy().copy()
    n = x.shape[-1]
    QK = np.fft.fftfreq(n) * n
    pick = np.nonzero(SA_RNG.rand(len(x)) < a.shift_aug)[0]
    for i in pick:
        s_ = int(SA_RNG.randint(a.shift_min, a.shift_max + 1)) * (1 if SA_RNG.rand() < 0.5 else -1)
        if a.shift_mode == "circ":      # experiment 60 diagnostics: circular shift (phase ramp, no zeros)
            y_ = np.roll(x[i], s_, -1)
        elif a.shift_mode == "quad":    # experiment 68: zero-mean dispersion, group delay 2 s k / N
            Zi = np.fft.fft(x[i, 0].astype(np.float64) + 1j * x[i, 1].astype(np.float64))
            Pi = np.abs(Zi) ** 2
            kc = float((Pi * QK).sum() / max(Pi.sum(), 1e-30))   # spectral energy centroid: zero mean group delay
            zq = np.fft.ifft(Zi * np.exp(-2j * np.pi * s_ * (QK - kc) ** 2 / n ** 2))
            y_ = np.stack([zq.real, zq.imag]).astype(x.dtype)
        elif a.shift_mode in ("phs", "mag"):   # experiment 73: random smooth all-pass / random smooth gain
            Zi = np.fft.fft(x[i, 0].astype(np.float64) + 1j * x[i, 1].astype(np.float64))
            zq = np.fft.ifft(pert_phs(Zi, s_, SA_RNG)[0] if a.shift_mode == "phs" else pert_mag(Zi, SA_RNG, a.mag_db)[0])
            y_ = np.stack([zq.real, zq.imag]).astype(x.dtype)
        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed
            y_ = x[i].copy()
            if s_ > 0:
                y_[:, :s_] = 0
            else:
                y_[:, n + s_:] = 0
        else:
            y_ = np.zeros_like(x[i])
            if s_ > 0:
                y_[:, s_:] = x[i, :, :n - s_]
            else:
                y_[:, :n + s_] = x[i, :, -s_:]
        x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / n)
    SA["seen"] += len(x)
    SA["shifted"] += len(pick)
    SA["calls"] += 1
    if SA["calls"] <= 2:
        log(f"  shift_aug check: {len(pick)}/{len(x)} shifted; mean power after {float((x ** 2).sum((1, 2)).mean() / n):.4f}")
    return torch.from_numpy(x)


OL = []   # experiment 62: orbit-loss values of the epoch


def orbit_extra(out, y):
    """experiment 62 / 114: label smoothing, per-branch orbit loss, and optional orbit-to-copy0 self-distillation"""
    extra = 0.0
    if a.label_smooth:   # (1 - e) NLL + e x uniform cross-entropy
        extra = extra + a.label_smooth * (-(out.mean(1)).mean() - F.nll_loss(out, y))
    if a.orbit_loss != "none":
        lb = F.log_softmax(model.branch_logits, -1)   # (n, m, C)
        if a.orbit_loss == "sup":
            nll_b = -lb.gather(2, y[:, None, None].expand(-1, lb.shape[1], 1)).mean()
            if a.label_smooth and (a.efloor or a.orb_eval != "rand" or a.orbit_sd):
                reg = (1.0 - a.label_smooth) * nll_b + a.label_smooth * (-(lb.mean(-1)).mean())
            else:
                reg = nll_b
        else:
            od = out.detach()[:, None, :]
            reg = (od.exp() * (od - lb)).sum(-1).mean()
        OL.append(float(reg))
        extra = extra + a.orbit_lambda * reg
    if a.orbit_sd:
        lb0 = F.log_softmax(model.branch_logits[:, 0, :], -1)
        od0 = out.detach()
        extra = extra + a.orbit_sd * (od0.exp() * (od0 - lb0)).sum(-1).mean()
    return extra


PROTO = torch.zeros(TX, a.d_model, device=DEV)
PROTO_SET = torch.zeros(TX, dtype=torch.bool, device=DEV)
PL = []


def proto_step(h, y, s, ep):
    """TP: EMA prototypes from the batch's aligned windows (no gradient); from epoch 2, lam x cross-entropy of
    cosine / tau to the prototypes for the weak and no-L-STF windows"""
    hn = F.normalize(h, dim=1)
    with torch.no_grad():
        al = s == 0
        for c in torch.unique(y[al]).tolist():
            m_ = hn[al & (y == c)].mean(0)
            PROTO[c] = m_ if not bool(PROTO_SET[c]) else a.proto_mom * PROTO[c] + (1 - a.proto_mom) * m_
            PROTO_SET[c] = True
    hard = (s == 3) | (s == 4)
    if ep < 2 or not bool(hard.any()) or not bool(PROTO_SET.all()):
        return torch.zeros((), device=h.device)
    l_ = F.cross_entropy(hn[hard] @ F.normalize(PROTO, dim=1).t() / a.proto_tau, y[hard])
    PL.append(float(l_))
    return a.proto * l_


BD_G = torch.Generator(device=DEV)
BD_G.manual_seed(a.seed + 17)
BD = {"seen": 0, "hit": 0}
FK_MHZ = (torch.arange(256, dtype=torch.float64, device=DEV) - 128) * FS / 256 / 1e6


def band_drop(x, p_, gen):
    """experiment 55 TS. x (B, 2, 256) on the GPU. Each window with probability p_: 1..bd_nmax sub-bands (width
    bd_wmin..bd_wmax MHz, centre uniform in +-8.3 MHz, attenuation bd_amin..bd_amax dB; overlapping bands take the
    deeper attenuation) times the gain plus complex Gaussian noise at the window's floor (mean power of bins
    |k| >= 102), unit mean power. Returns the batch (untouched windows bit-identical), the window mask, the bin mask
    and the power spectra before / after (before the renormalisation)"""
    B_ = len(x)
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1)
    P = Z.abs() ** 2
    floor = torch.cat([P[:, :27], P[:, 230:]], 1).mean(1, keepdim=True)
    hit = torch.rand(B_, generator=gen, device=DEV) < p_
    nb = torch.randint(1, a.bd_nmax + 1, (B_,), generator=gen, device=DEV)
    gain = torch.ones(B_, 256, dtype=torch.float64, device=DEV)
    mask = torch.zeros(B_, 256, dtype=torch.bool, device=DEV)
    for j in range(a.bd_nmax):
        c_ = (torch.rand(B_, generator=gen, device=DEV, dtype=torch.float64) * 2 - 1) * 8.3
        w_ = a.bd_wmin + torch.rand(B_, generator=gen, device=DEV, dtype=torch.float64) * (a.bd_wmax - a.bd_wmin)
        at_ = a.bd_amin + torch.rand(B_, generator=gen, device=DEV, dtype=torch.float64) * (a.bd_amax - a.bd_amin)
        m_ = (hit & (nb > j))[:, None] & ((FK_MHZ[None] - c_[:, None]).abs() <= w_[:, None] / 2)
        gain = torch.where(m_, torch.minimum(gain, torch.pow(10.0, -at_[:, None] / 20).expand(-1, 256)), gain)
        mask = mask | m_
    noise = torch.complex(torch.randn(B_, 256, generator=gen, device=DEV, dtype=torch.float64),
                          torch.randn(B_, 256, generator=gen, device=DEV, dtype=torch.float64)) * torch.sqrt(floor / 2)
    Z2 = Z * gain + noise * mask
    z2 = torch.fft.ifft(torch.fft.ifftshift(Z2, dim=1), dim=1)
    z2 = z2 / torch.sqrt((z2.abs() ** 2).mean(1, keepdim=True))
    out = torch.where(hit[:, None, None], torch.stack([z2.real, z2.imag], 1).float(), x)
    return out, hit, mask, P, Z2.abs() ** 2


if a.band_drop:   # experiment 55 TS self-check (own generator: the training stream is not moved)
    assert a.arm == "T", "--band_drop is for arm T only"
    with torch.no_grad():
        _g = torch.Generator(device=DEV)
        _g.manual_seed(0)
        _xg = torch.from_numpy(xs).to(DEV)
        _o0 = band_drop(_xg, 0.0, _g)[0]
        _o1, _h1, _m1, _Pb, _Pa = band_drop(_xg, 1.0, _g)
        _hh = band_drop(_xg, a.band_drop, _g)[1]
        _nm = _m1.sum(1).clamp(min=1)
        _drop = 10 * torch.log10(((_Pa * _m1).sum(1) / _nm) / ((_Pb * _m1).sum(1) / _nm + 1e-300))
        chk["band_drop"] = dict(identity=float((_o0 - _xg).abs().max()), power=float(((_o1 ** 2).sum((1, 2)) / 256 - 1).abs().max()),
                                hit_frac=float(_hh.float().mean()), drop_db_median=float(_drop[_m1.any(1)].median()),
                                bins_masked_mean=float(_m1.float().sum(1).mean()), all_hit=bool(_h1.all()))
    log(f"self-check band drop (identity 0, power <= 1e-4, hit fraction p +- 0.05, median drop <= -10 dB): {chk['band_drop']}")
    assert (chk["band_drop"]["identity"] == 0 and chk["band_drop"]["power"] <= 1e-4 and chk["band_drop"]["all_hit"]
            and abs(chk["band_drop"]["hit_frac"] - a.band_drop) <= 0.05 and chk["band_drop"]["drop_db_median"] <= -10), "band-drop self-check failed: stop"


# ---------------------------------------------------------------- training (authors' rule)
hist, best, bad, step, stop = [], float("inf"), 0, 0, False
KLS = []
best_state, best_ep = None, 0
if a.eval_from:   # experiment 63: evaluation only
    _p = a.eval_from.format(r=a.round, seed=a.seed)
    _ck = torch.load(_p, map_location=DEV, weights_only=False)
    model.load_state_dict(_ck["state"])
    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    best_ep = int(_ck["epoch"])
    chk["exp63_eval_from"] = dict(path=_p, epoch=best_ep, trained_args={k: _ck["args"].get(k) for k in
                                  ("arm", "orbit_max", "orbit_step", "orbit_loss", "orbit_drop", "shift_aug", "round", "seed")},
                                  eval_shifts=(model.shifts.tolist() if a.arm == "O" else None))
    log(f"exp63 evaluation only: {chk['exp63_eval_from']}")
    assert _ck["args"]["arm"] == a.arm and _ck["args"]["round"] == a.round and _ck["args"]["seed"] == a.seed, "weights do not match: stop"
    a.epochs = 0
for ep in range(1, a.epochs + 1):
    model.train()
    te = time.time()
    tl, tc, tn = 0.0, 0, 0
    for xb, yb, sb in train_loader:
        if a.shift_aug:
            xb = shift_batch(xb)
        if a.awgn:   # experiment 77
            xb = awgn_batch(xb)
        xb, yb = xb.to(DEV), yb.long().to(DEV)
        if a.band_drop:   # TS
            with torch.no_grad():
                xb, _hit = band_drop(xb, a.band_drop, BD_G)[:2]
            BD["seen"] += len(xb)
            BD["hit"] += int(_hit.sum())
        if a.warmup and step < a.warmup:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / a.warmup
        opt.zero_grad(set_to_none=True)
        if a.arm == "R":
            with torch.no_grad():
                xt_ = perturb(xb, a.pert_db, a.pert_rad)
            lo = F.log_softmax(model(torch.cat([xb, xt_]))[1], 1)
            out, outp = lo[:len(yb)], lo[len(yb):]
            ce = 0.5 * (F.nll_loss(out, yb) + F.nll_loss(outp, yb))
            kl = 0.5 * ((out.exp() * (out - outp)).sum(1).mean() + (outp.exp() * (outp - out)).sum(1).mean())
            loss = ce + a.lam * kl
            KLS.append(float(kl))
        else:
            h_, lg_ = model(xb)
            out = F.log_softmax(lg_, 1)
            if a.state_weight:   # TW
                loss = (F.nll_loss(out, yb, reduction="none") * W_T[sb.to(DEV)]).mean()
            else:
                loss = F.nll_loss(out, yb)
            if a.proto:          # TP
                loss = loss + proto_step(h_, yb, sb.to(DEV), ep)
            if a.label_smooth or a.orbit_sd or (a.arm in ("O", "P", "Q") and a.orbit_loss != "none"):   # experiments 62, 63, 80, 82, 114
                loss = loss + orbit_extra(out, yb)
        loss.backward()
        opt.step()
        step += 1
        tl += loss.item() * len(yb)
        tc += (out.argmax(1) == yb).sum().item()
        tn += len(yb)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    vl, va = run_eval(val_loader)
    lr_now = opt.param_groups[0]["lr"]
    if step >= a.warmup:
        sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now,
                     sec=time.time() - te, kl=float(np.mean(KLS)) if KLS else None,
                     proto=float(np.mean(PL)) if PL else None, orbit=float(np.mean(OL)) if OL else None))
    KLS = []
    PL.clear()
    OL.clear()
    msg = f"ep {ep} train {tl / tn:.4f} / {100 * tc / tn:.2f}%  val {vl:.4f} / {va:.2f}%  lr {lr_now:.2e}  {time.time() - te:.1f}s"
    if vl < best:
        best, bad, best_ep = vl, 0, ep
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        msg += "  * best"
    else:
        bad += 1
    log(msg)
    if stop or bad >= 10:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best val loss {best:.4f}")
        break

# ---------------------------------------------------------------- evaluation (qwen_run_v5's sets and files)
assert best_state is not None, "validation loss never finite"
torch.save({"state": best_state, "args": vars(a), "epoch": best_ep}, wpath)
model.load_state_dict(best_state)
model.eval()
if a.wsc:   # experiment 84, report only: how much the branch is used after training
    with torch.no_grad():
        _xg = torch.from_numpy(np.ascontiguousarray(xs[:1024])).to(DEV)
        if a.arm == "T":
            _hm = model.main(_xg)
        else:
            _S = model.copies(_xg)
            _hm = model.body(_S.reshape(_S.shape[0] * _S.shape[1], 2, _S.shape[-1])).reshape(_S.shape[0], _S.shape[1], -1).mean(1)
        _w = model.wsc(_xg)
    _rat = (_w.norm(dim=1) / _hm.norm(dim=1).clamp(min=1e-12)).cpu().numpy()
    chk["exp84_trained"] = dict(gamma=float(model.wsc.gamma), ratio_pct=[float(np.percentile(_rat, q_)) for q_ in (10, 50, 90)])
    log(f"exp84 trained branch (gamma; |gamma W g| / |h| percentiles 10/50/90): {chk['exp84_trained']}")
if a.rel_embed:   # report only: does the trained model use the reliability input?
    with torch.no_grad():
        chk["rel_norm"] = {str(v_): float(model.rel(torch.tensor([[v_ / 10.0]], device=DEV)).norm()) for v_ in (-40, -30, -20, -10, 0)}
    log(f"reliability vector norm by relative token energy (dB): {chk['rel_norm']}")
if a.band_drop:
    chk["band_drop_train"] = dict(BD, frac=BD["hit"] / max(BD["seen"], 1))
    log(f"band drop during training: {chk['band_drop_train']}")


WBUF = []   # experiment 66: orbit weights of the current predict_probs call


def predict_probs(x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            out.append(torch.softmax(o, 1).cpu().numpy())
            if a.arm == "O" and a.orbit_weight != "none":   # experiment 66
                WBUF.append(model.last_wts.float().cpu().numpy())
    return np.concatenate(out)


def predict_probs_c0(x):
    """experiment 114: single-pass copy-0 evaluation (K = 1, 9x faster than K = 9)"""
    if a.arm != "P":
        return predict_probs(x)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV)
            Z = spec80(xb)
            if getattr(model, "lsc", None) is not None:
                Z = model.lsc(Z)
            S0 = torch.stack([Z.real, Z.imag], 1).to(xb.dtype)
            o0 = model.head(model.drop(model.body(S0)))
            out.append(torch.softmax(o0, 1).cpu().numpy())
    return np.concatenate(out)



def predict_tau(x):
    """experiment 58: tau and |v| of every window (arm K)"""
    t_, v_ = [], []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            tt, vv = model.canon(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            t_.append(tt.float().cpu().numpy()), v_.append(vv.float().cpu().numpy())
    return np.concatenate(t_), np.concatenate(v_)


U = {(r, d): load_single_dataset(a.dataset, r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
uid_all = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in tr_units])
_, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
xt = np.concatenate([U[u][0] for u in tr_units])
yt = np.concatenate([U[u][1] for u in tr_units])
assert np.array_equal(yt[vidx], y_va) and np.allclose(xt[vidx], x_va), "val split differs from main.prepare_dataset"
sets = {"seen_same": (xt[vidx], yt[vidx], uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    sets[c] = (np.concatenate([U[u][0] for u in us]), np.concatenate([U[u][1] for u in us]),
               np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us]))
entry = {"cond": {}, "n_val": int(len(vidx))}
P, Y, UI, CI = [], [], [], []
PM7 = []   # experiment 110
PM7V2, PCFR, PC0 = [], [], []   # experiment 114
_zc = lambda v: np.asarray(v[:, 0], np.float64) + 1j * np.asarray(v[:, 1], np.float64)
if a.m7:   # M7 is fitted on the network's training windows; nothing of the network changes
    import m7_inv as M7  # noqa: E402
    _m7 = M7.fit(M7.band_features(_zc(x_tr)), np.asarray(y_tr).astype(int), TX)
    entry["cond_m7"] = {}
    chk["exp110"] = dict(n_fit=int(len(y_tr)), parameters=int(M7.n_parameters(TX)), a=1.0)
if a.m7v2:   # experiment 114: M7' + counterfactual stability u(x) + single-pass copy-0
    import m7_inv2 as M72  # noqa: E402
    _tr_idx, _vidx_chk = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
    assert np.array_equal(_vidx_chk, vidx) and np.array_equal(yt[_tr_idx], y_tr) and np.allclose(xt[_tr_idx], x_tr), "m7v2: train split order mismatch: stop"
    _utr = uid_all[_tr_idx]
    _m7v2 = M72.fit(_zc(x_tr), np.asarray(y_tr).astype(int), TX, u_tr=_utr)
    for _ek in ("cond_m7v2", "cond_m7v2_alone", "cond_c0", "cond_c0_m7v2", "cond_cfr"):
        entry[_ek] = {}
    chk["exp114_m7v2"] = dict(n_fit=int(len(y_tr)), n_units=int(len(np.unique(_utr))), k_rx=int(len(rx_train)),
                              parameters=int(M72.n_parameters(TX)), eps=0.05, gamma=4.0)
WL = []   # experiment 66
TAU, VAB = [], []
for ci, c in enumerate(dfe.CONDS):
    x, y, uid = sets[c]
    WBUF.clear()
    pr = predict_probs(x)
    if WBUF:   # experiment 66
        WL.append(np.concatenate(WBUF).astype(np.float16))
    if a.arm == "K":
        _tv = predict_tau(x)
        TAU.append(_tv[0]), VAB.append(_tv[1])
    pred = pr.argmax(1)
    entry["cond"][c] = dict(overall=dfe.by_model(pred == y, uid), units=dfe.unit_table(pred, y, uid))
    if a.m7:   # experiment 110: the network's probabilities fused with M7's evidence
        _sf = M7.fuse(pr, M7.evidence(M7.band_features(_zc(x)), _m7))
        _pf = _sf.argmax(1)
        entry["cond_m7"][c] = dict(overall=dfe.by_model(_pf == y, uid), units=dfe.unit_table(_pf, y, uid))
        _sf = np.exp(_sf - _sf.max(1, keepdims=True))
        PM7.append((_sf / _sf.sum(1, keepdims=True)).astype(np.float16))
    if a.m7v2:
        _prc = predict_probs(M72.derotate_x_np(x, _m7v2["cal"]))
        _pr0 = predict_probs_c0(x)
        _ev2 = M72.evidence(_zc(x), _m7v2)
        _sf2 = M72.fuse(pr, _ev2, p_cfr=_prc, k_rx=len(rx_train), eps=0.05)
        _sf2_0 = M72.fuse(_pr0, _ev2, p_cfr=None, k_rx=len(rx_train), eps=0.05)
        for _ek, _pp in (("cond_m7v2", _sf2.argmax(1)), ("cond_m7v2_alone", _ev2.argmax(1)),
                         ("cond_c0", _pr0.argmax(1)), ("cond_c0_m7v2", _sf2_0.argmax(1)), ("cond_cfr", _prc.argmax(1))):
            entry[_ek][c] = dict(overall=dfe.by_model(_pp == y, uid), units=dfe.unit_table(_pp, y, uid))
        _sf2e = np.exp(_sf2 - _sf2.max(1, keepdims=True))
        PM7V2.append((_sf2e / _sf2e.sum(1, keepdims=True)).astype(np.float16))
        PCFR.append(_prc.astype(np.float16))
        PC0.append(_pr0.astype(np.float16))
    P.append(pr.astype(np.float16)), Y.append(y.astype(np.int8)), UI.append(uid.astype(np.int16))
    CI.append(np.full(len(y), ci, np.int8))
np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), probs=np.concatenate(P), label=np.concatenate(Y),
                    unit=np.concatenate(UI), cond=np.concatenate(CI), cond_names=np.array(dfe.CONDS),
                    **(dict(tau=np.concatenate(TAU), vabs=np.concatenate(VAB)) if a.arm == "K" else {}),
                    **(dict(orbit_w=np.concatenate(WL)) if WL else {}), **(dict(probs_m7=np.concatenate(PM7)) if PM7 else {}),
                    **(dict(probs_m7v2=np.concatenate(PM7V2), probs_cfr=np.concatenate(PCFR), probs_c0=np.concatenate(PC0)) if PM7V2 else {}))
if a.m7:
    log("eval + M7 " + " ".join(f"{c} {entry['cond_m7'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
if a.m7v2:
    log("eval + M7' " + " ".join(f"{c} {entry['cond_m7v2'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
    log("eval M7' alone " + " ".join(f"{c} {entry['cond_m7v2_alone'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
    log("eval copy0 (K=1) " + " ".join(f"{c} {entry['cond_c0'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
if a.arm == "K":
    _cr = np.concatenate(CI) == dfe.CONDS.index("CR")
    _vv = np.concatenate(VAB)[_cr]
    chk["exp58_trained"] = dict(vabs_pct=[float(np.percentile(_vv, q_)) for q_ in (0, 1, 10, 50, 90)],
                                tau_pct=[float(np.percentile(np.concatenate(TAU)[_cr], q_)) for q_ in (0, 10, 50, 90, 100)])
    log(f"trained canonicaliser on CR windows (|v| percentiles 0/1/10/50/90; tau percentiles 0/10/50/90/100): {chk['exp58_trained']}")
log("eval " + " ".join(f"{c} {entry['cond'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
if a.arm == "S" and a.ref != "mag":   # report only: the learned reference taps / weights
    _tp = (model.ref.v if a.ref == "lin" else model.ref.w).detach().cpu().numpy().reshape(2, -1)
    chk["exp60_taps"] = dict(real=[float(v_) for v_ in _tp[0]], imag=[float(v_) for v_ in _tp[1]])
    log(f"learned reference ({a.ref}): {chk['exp60_taps']}")

# report only: zero-padded shifts of the CR test set (fixed random signs)
x, y, _ = sets["CR"]
shift_res = {}
for tau in (8, 16):
    sg = np.random.RandomState(4600 + a.round).choice([-1, 1], size=len(y)) * tau
    xs_ = np.zeros_like(x)
    for v in (-tau, tau):
        m = sg == v
        if v > 0:
            xs_[m, :, v:] = x[m, :, :-v]
        else:
            xs_[m, :, :v] = x[m, :, -v:]
    xs_ = xs_ / np.sqrt((xs_.astype(np.float64) ** 2).sum((1, 2), keepdims=True) / 256)
    shift_res[f"zshift{tau}"] = float(100 * (predict_probs(xs_).argmax(1) == y).mean())
log(f"CR zero-padded shifts: {shift_res}")
json.dump({"args": vars(a), "params": n_par, "selfcheck": chk, "history": hist, "best_epoch": best_ep,
           "res": {f"r{a.round}_s{a.seed}": entry}, "cr_shift": shift_res,
           "shift_aug": dict(SA, p=a.shift_aug, smin=a.shift_min, smax=a.shift_max)},
          open(os.path.join(a.workdir, f"{TAG}.json"), "w"), indent=1)
log("DONE")
