"""qwen_cotrain.py (2026-11-30, experiment 40, user: "登记并写代码"; pre-registered in 千问实验记录.md, design in
03_experiments/合成单模型调研_11-30.md): ONE Qwen3.5-0.8B decoder co-trained, in ONE run, on the two views of the main
method (PolyViT-style co-training: view-specific tokenizers and heads, shared decoder, one view per optimiser step).
  spectral view = the reader B exactly (qwen_lm_v12.py, --input freq, --stage sft): centred 256-point FFT / sqrt(256)
    -> Conv1d patches (2 -> H, kernel 16, stride 8, 31 tokens) -> LayerNorm (no affine) x gain -> inserted at <SIGNAL>
    in B's chat prompt -> the decoder -> the (tied) language-model head; loss = mean cross-entropy over the answer digit
    and <|im_end|> (sft_loss); accuracy = argmax over the TX digit tokens.
  waveform view = the reader P-aug exactly (qwen_run_v6.py --input time --shift_aug 0.5): the power-normalised window,
    each training window shifted with probability 0.5 by 3..20 samples (RandomState(seed + 7), shift_batch verbatim)
    -> its own Conv1d patch projector -> LayerNorm x gain -> the decoder (no prompt) -> mean over tokens -> dropout 0.1
    -> Linear(H, TX); loss = NLL on log-softmax.
  Shared: every decoder layer, the final norm, the token embeddings / tied head (the head is used by the spectral view
  only). One Adam (lr 1e-4, wd 0) over everything; steps alternate spectral / waveform; every epoch passes every
  training window once through each view (spectral order: np.random.permutation as B; waveform order:
  RandomState(seed + 13)); linear warm-up over --warmup global steps (default 400 = 200 per view, as B and P); clip 1.0;
  bf16 autocast; gradient checkpointing; ReduceLROnPlateau(0.1, patience 5, min 1e-6) on the SUM of the two views'
  validation losses.
  Selection / early stopping (patience 10, cap 200 epochs): validation accuracy (seen_same = the authors' 30 % split of
  the training receivers) of the MAIN METHOD's reading ("ours", exp38_eval.py's full()): spectral reading of x, plus
  the spectral reading of the re-synchronised copy x' of every shifted window that is not exempt (D > 0 and f_t >= 0.5
  of the predicted transmitter, f_t from the validation split's detector fields), plus the waveform view's
  log-softmax on every window with snr0 < 10 dB; argmax of the summed log-probabilities. The best state is rounded to
  bf16 before the final outputs (as B).
Detector fields exactly as qwen_lm_v12.py --stage fresh (fresh_data2.snr0; resync_eval.resync(x, T_REF, the authors'
preprocessing)), loaded by absolute path from this script's directory, md5 sums recorded.
Outputs (WORKDIR, TAG = cotrain_<dataset>_r<round>_s<seed>):
  fresh_TAG.npz: B's field names for seen_same / seen_d34 / CR / CRD / CRf / CRDf (<set>_probs = spectral digit
    softmax, _y, _unit, _k, _snr0, _cls, _D, _Dest, _rs_idx, _rs_probs = spectral reading of the re-synchronised
    shifted windows) PLUS <set>_logits = the waveform view's logits, so exp38_eval.py's readings apply with this one
    file as both "B" and "P-aug";
  TAG.json: args, prompt, history, best epoch, validation numbers, accuracies on seen_same / seen_d34 ONLY (the test
    sets' accuracies are neither printed nor stored here: experiment 40 reads them only after the registration of the
    formal run); checks; md5 sums; weights/TAG.pt (bf16 best state) written last.
--check_det B.npz: B's qwen_lm_v11 / v12 --stage fresh file of the same dataset / seed / fold: y, unit, k, cls, D, Dest,
  rs_idx identical on every set (assert); snr0 bit-identical or max |difference| <= 1e-3 dB.
--stage selftest (registered self-tests 1-4; no training): B's checkpoint in the spectral path must reproduce B's json
  seen_same accuracy, P-aug's checkpoint in the waveform path P-aug's, within max(0.05, --tol_pkts packets); the
  validation detector fields must equal B's file; the in-script "ours" on the validation split (B + P-aug loaded)
  must equal the same reading computed from B's and P-aug's per-window files (--selftest_b_fresh / --selftest_p_fresh)
  within --tol_pkts packets. Writes WORKDIR/selftest_TAG.json and prints SELFTEST_PASS.
Smoke: --max_steps N stops training after N global steps; --eval_max M evaluates fixed random subsets of M windows.
usage (in R, PYTHONPATH=$R/baselines/_shims): python pilot/qwen_cotrain.py --code IBRFF_DIR --qwen MODEL_DIR
          --workdir DIR [--dataset ManyRx] --round r --seed s [--check_det B.npz] [--stage selftest ...]
"""
import argparse
import hashlib
import importlib.util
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
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"])
p.add_argument("--round", type=int, default=0)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--stage", default="train", choices=["train", "selftest"])
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--warmup", type=int, default=400, help="global steps (the views alternate: 200 per view)")
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--eval_bs_f", type=int, default=128, help="spectral evaluation batch (B's eval_bs)")
p.add_argument("--eval_bs_t", type=int, default=256, help="waveform evaluation batch (P's eval_bs)")
p.add_argument("--shift_aug", type=float, default=0.5)
p.add_argument("--shift_min", type=int, default=3)
p.add_argument("--shift_max", type=int, default=20)
p.add_argument("--flag_db", type=float, default=10.0, help="waveform view added where snr0 < this (main method)")
p.add_argument("--exempt", type=float, default=0.5, help="f_t threshold of the late-transmitter exemption")
p.add_argument("--max_steps", type=int, default=0, help="smoke: stop training after this many global steps")
p.add_argument("--eval_max", type=int, default=0, help="smoke: evaluate fixed random subsets of this many windows")
p.add_argument("--check_det", default="", help="B's --stage fresh file of the same dataset / seed / fold")
p.add_argument("--tol_pkts", type=int, default=3)
p.add_argument("--selftest_b", default="")
p.add_argument("--selftest_b_json", default="")
p.add_argument("--selftest_b_fresh", default="")
p.add_argument("--selftest_p", default="")
p.add_argument("--selftest_p_json", default="")
p.add_argument("--selftest_p_fresh", default="")
a = p.parse_args()
assert a.stage == "train" or all([a.selftest_b, a.selftest_b_json, a.selftest_b_fresh, a.selftest_p,
                                   a.selftest_p_json, a.selftest_p_fresh, a.check_det]) and not a.eval_max, \
    "--stage selftest needs the six --selftest_* files and --check_det, full sets"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402
from utils.load_data import preprocessing as authors_pre  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def load_here(name):   # by absolute path: never a same-named copy inside --code (as qwen_lm_v12.py)
    path = os.path.join(HERE, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


fdat, _M1 = load_here("fresh_data2")
rse, _M2 = load_here("resync_eval")
MODULES = dict(cotrain=[os.path.abspath(__file__), hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()],
               fresh_data=_M1, resync_eval=_M2, diag_fan_errors=os.path.abspath(dfe.__file__))

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # qwen_lm_v10 / qwen_run_v2: diag_fan_errors' tables for the 12 ManySig receivers
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
TAG = f"cotrain_{a.dataset}_r{a.round}_s{a.seed}"
SMOKE = bool(a.max_steps or a.eval_max)
t0 = time.time()
JSON_OUT = os.path.join(a.workdir, f"{TAG}.json") if a.stage == "train" else os.path.join(a.workdir, f"selftest_{TAG}.json")
NPZ_OUT = os.path.join(a.workdir, f"fresh_{TAG}.npz")
for _f in ([JSON_OUT, NPZ_OUT] if a.stage == "train" else [JSON_OUT]):
    if os.path.exists(_f) and not SMOKE:
        sys.exit(f"{_f} exists: not overwritten")


def log(msg):
    print(f"[cotrain {TAG} {time.time() - t0:7.0f}s] {msg}", flush=True)


log(f"modules {MODULES}")

# ---------------------------------------------------------------- data (qwen_lm_v12.py, units "all", verbatim)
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
SETS = {"seen_same": (xt[vidx], yt[vidx].astype(np.int64), uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    SETS[c] = (np.concatenate([U[u][0] for u in us]), np.concatenate([U[u][1] for u in us]).astype(np.int64),
               np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us]))
del U, xt, yt
x_tr = x_tr.astype(np.float32)


def to_freq(x):   # qwen_lm_v12.py, verbatim
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / np.sqrt(z.shape[1])
    return np.stack([Z.real, Z.imag], 1).astype(np.float32)


XF_TR = to_freq(x_tr)

# ---------------------------------------------------------------- prompt and tokens (qwen_lm_v12.py, input freq)
tok = AutoTokenizer.from_pretrained(a.qwen)
SIG = "<SIGNAL>"
ASK = f"Which transmitter (0-{TX - 1}) sent it? Answer with one digit."
content = f"Here is the preamble of a received WiFi packet: {SIG}\n{ASK}"
try:
    prompt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
except Exception as e:   # noqa: BLE001
    log(f"chat template failed ({e!r}); using the plain ChatML form")
    prompt = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
log("prompt: " + repr(prompt))
SEGS = [tok(s, add_special_tokens=False)["input_ids"] for s in prompt.split(SIG)]
assert len(SEGS) == 2
DIG = []
for k in range(TX):
    ids = tok(str(k), add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"digit {k} is not one token: {ids}"
    DIG.append(ids[0])
EOS = tok.convert_tokens_to_ids("<|im_end|>")
assert isinstance(EOS, int) and EOS >= 0
log(f"segments {[len(s) for s in SEGS]} digits {DIG} eos {EOS}")


# ---------------------------------------------------------------- model
class CoRFF(nn.Module):
    """spectral path = qwen_lm_v12.LMRFF (patch / in_norm / gain, prompt, tied head); waveform path = qwen_run.QwenRFF
    (patch_t / in_norm / gain_t, mean over tokens, drop_t, head_t); one decoder lm"""

    def __init__(self, qwen_dir):
        super().__init__()
        try:
            from transformers import Qwen3_5ForConditionalGeneration as Cls
        except ImportError:
            from transformers import AutoModelForImageTextToText as Cls
        full = Cls.from_pretrained(qwen_dir, dtype=torch.float32)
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
        self.patch = nn.Conv1d(2, self.H, kernel_size=16, stride=8)       # spectral (B)
        self.in_norm = nn.LayerNorm(self.H, elementwise_affine=False)      # no parameters (shared by both paths)
        self.gain = nn.Parameter(torch.tensor(self.emb_rms))
        self.patch_t = nn.Conv1d(2, self.H, kernel_size=16, stride=8)     # waveform (P-aug)
        self.gain_t = nn.Parameter(torch.tensor(self.emb_rms))
        self.drop_t = nn.Dropout(a.dropout)
        self.head_t = nn.Linear(self.H, TX)

    def sig(self, x):   # LMRFF.sig, k = 0
        return (self.in_norm(self.patch(x).transpose(1, 2).float()) * self.gain).float()

    def answer_logits(self, emb, pos):   # LMRFF.answer_logits
        h = self.lm(inputs_embeds=emb, use_cache=False).last_hidden_state
        ar = torch.arange(len(pos), device=h.device)
        return self.head(h[ar, pos]).float(), self.head(h[ar, pos + 1]).float()

    def wave(self, x):   # QwenRFF.forward
        t = self.patch_t(x).transpose(1, 2)                     # (B, 31, H)
        t = self.in_norm(t) * self.gain_t
        h = self.lm(inputs_embeds=t, use_cache=False).last_hidden_state
        f = h.float().mean(1)
        return f, self.head_t(self.drop_t(f))


model = CoRFF(a.qwen).cuda()
SEG_T = [torch.tensor(s, dtype=torch.long, device="cuda") for s in SEGS]
DIG_T = torch.tensor(DIG, device="cuda")
PLEN = sum(len(s) for s in SEGS) + 31
SKIP = {"head.weight"} if model.tied else set()   # tied to lm.embed_tokens.weight: stored once (as qwen_lm_v12.py)
WAVE_KEYS = {"patch_t.weight", "patch_t.bias", "gain_t", "head_t.weight", "head_t.bias"}
SPEC_KEYS = {"patch.weight", "patch.bias", "gain"}
train_params = [q for q in model.parameters() if q.requires_grad]
n_par = sum(q.numel() for q in model.parameters())
log(f"model H={model.H} emb_rms={model.emb_rms:.4f} tied lm_head {model.tied} params {n_par / 1e6:.1f} M "
    f"(trainable {sum(q.numel() for q in train_params) / 1e6:.2f} M) layers {len(model.lm.layers)} torch {torch.__version__}")


# ---------------------------------------------------------------- spectral view (qwen_lm_v12.py gather / embed / sft_loss / evaluate)
def embed_f(xf_b, y):
    """inputs_embeds = prompt segment 0, 31 spectral tokens, prompt segment 1, answer (true digit, <|im_end|>)"""
    E = model.lm.get_input_embeddings()
    B = len(y)
    ans = torch.stack([DIG_T[y], torch.full_like(y, EOS)], 1)
    parts = [E(SEG_T[0]).unsqueeze(0).expand(B, -1, -1)]
    parts.append(model.sig(xf_b).to(parts[0].dtype))
    parts.append(E(SEG_T[1]).unsqueeze(0).expand(B, -1, -1))
    parts.append(E(ans))
    return torch.cat(parts, 1), torch.full((B,), PLEN - 1, device="cuda", dtype=torch.long)


def sft_loss(ld, le, y):
    return 0.5 * (F.cross_entropy(ld, DIG_T[y]) + F.cross_entropy(le, torch.full_like(y, EOS)))


@torch.no_grad()
def eval_spec(xf, y):
    """-> mean loss, restricted acc, free acc, digit probs (n, TX) float32"""
    model.eval()
    tot, P, OKF = 0.0, [], []
    for i in range(0, len(y), a.eval_bs_f):
        xb = torch.from_numpy(np.ascontiguousarray(xf[i:i + a.eval_bs_f])).cuda()
        yb = torch.from_numpy(y[i:i + a.eval_bs_f]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pos = embed_f(xb, yb)
            ld, le = model.answer_logits(emb, pos)
        tot += sft_loss(ld, le, yb).item() * len(yb)
        P.append(torch.softmax(ld[:, DIG_T], 1).cpu().numpy())
        OKF.append((ld.argmax(1) == DIG_T[yb]).cpu().numpy())
    P = np.concatenate(P) if P else np.zeros((0, TX), np.float32)
    okf = np.concatenate(OKF) if OKF else np.zeros(0, bool)
    n = max(1, len(y))
    return tot / n, 100 * float((P.argmax(1) == y).mean()) if len(y) else 0.0, 100 * float(okf.mean()) if len(y) else 0.0, \
        P.astype(np.float32)


# ---------------------------------------------------------------- waveform view (qwen_run_v6.py run_eval / shift_batch)
@torch.no_grad()
def eval_wave(x, y):
    """-> mean NLL, acc, logits (n, TX) float32"""
    model.eval()
    tot, L = 0.0, []
    for i in range(0, len(y), a.eval_bs_t):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs_t], dtype=np.float32)).cuda()
        yb = torch.from_numpy(y[i:i + a.eval_bs_t]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model.wave(xb)[1]
        out = F.log_softmax(logit.float(), 1)
        tot += F.nll_loss(out, yb, reduction="sum").item()
        L.append(logit.float().cpu().numpy())
    L = np.concatenate(L) if L else np.zeros((0, TX), np.float32)
    return tot / max(1, len(y)), 100 * float((L.argmax(1) == y).mean()) if len(y) else 0.0, L.astype(np.float32)


SA = {"seen": 0, "shifted": 0, "calls": 0}
SA_RNG = np.random.RandomState(a.seed + 7)


def shift_batch(x):
    """qwen_run_v3 shift_batch: x (B, 2, 256) numpy -> randomly shifted, re-normalised copy (float32)"""
    x = x.copy()
    n = x.shape[-1]
    pick = np.nonzero(SA_RNG.rand(len(x)) < a.shift_aug)[0]
    for i in pick:
        s_ = int(SA_RNG.randint(a.shift_min, a.shift_max + 1)) * (1 if SA_RNG.rand() < 0.5 else -1)
        y_ = np.zeros_like(x[i])
        if s_ > 0:
            y_[:, s_:] = x[i, :, :n - s_]
        else:
            y_[:, :n + s_] = x[i, :, -s_:]
        x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / n)
    SA["seen"] += len(x)
    SA["shifted"] += len(pick)
    SA["calls"] += 1
    if SA["calls"] <= 3:
        log(f"  shift_aug check: {len(pick)}/{len(x)} shifted; mean power after {float((x ** 2).sum((1, 2)).mean() / n):.4f}")
    return x


# ---------------------------------------------------------------- the main method's reading (exp38_eval.py full(), verbatim)
def lg(p_):
    return np.log(np.maximum(p_.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def ours_pred(PF, rs_idx, PRS, D, s0, LT, f):
    LX = lg(PF)
    LR = np.zeros_like(LX)
    LR[rs_idx] = lg(PRS)
    sh = np.zeros(len(LX), bool)
    sh[rs_idx] = True
    skip = sh & (D.astype(int) > 0) & (f[LX.argmax(1)] >= a.exempt)
    fl = s0 < a.flag_db
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(LT), 0)).argmax(1)


def detect(x):
    """detector fields exactly as qwen_lm_v12.py --stage fresh"""
    s0 = fdat.snr0(x)
    xr, info = rse.resync(x, rse.T_REF, authors_pre)
    ch = np.nonzero(info["cls"] == 1)[0]
    keep = info["cls"] != 1
    assert np.array_equal(xr[keep], x[keep]), "unchanged packets differ after resync"
    return dict(s0=s0, cls=info["cls"], D=info["D"], Dest=info["D_est"], rs_idx=ch, xr=xr[ch])


def subset(n):   # fixed random subset (qwen_lm_v12 evaluate): sets are ordered by (rx, day, tx)
    if not a.eval_max or a.eval_max >= n:
        return np.arange(n)
    return np.sort(np.random.RandomState(0).permutation(n)[:a.eval_max])


# validation split: inputs of both views and the detector fields (once). The windows are SETS["seen_same"] (xt[vidx]),
# the array B's validation, B's / P's seen_same numbers and B's --stage fresh used (allclose to x_va, not necessarily
# bit-identical); the detector runs on the arrays as loaded, the model inputs are cast to float32 per batch.
SEL_V = subset(len(SETS["seen_same"][1]))
XV, YV = SETS["seen_same"][0][SEL_V], SETS["seen_same"][1][SEL_V]
DV = detect(XV)
XFV, XFV_RS = to_freq(XV), to_freq(DV["xr"])
_cv, _Dv = DV["cls"].astype(int), DV["D"].astype(int)
F_T = np.array([np.mean((_cv[YV == t] == 1) & (_Dv[YV == t] > 0)) if (YV == t).any() else 0.0 for t in range(TX)])
log(f"validation: {len(YV)} windows, cls {np.bincount(_cv, minlength=3).tolist()}, flagged (snr0 < {a.flag_db}) "
    f"{int((DV['s0'] < a.flag_db).sum())}, f_t {np.round(F_T, 3).tolist()}")


def val_all():
    lf, af, ff, PF = eval_spec(XFV, YV)
    _, _, _, PR = eval_spec(XFV_RS, YV[DV["rs_idx"]])
    lt, at, LT = eval_wave(XV, YV)
    po = ours_pred(PF, DV["rs_idx"], PR, DV["D"], DV["s0"], LT, F_T)
    return dict(loss_f=lf, acc_f=af, free_f=ff, loss_t=lt, acc_t=at, acc_ours=100 * float((po == YV).mean())), PF, PR, LT


def check_det_set(Bf, c, y, uid, k, det):
    """identical detector fields / packets with B's file (fresh_u.py's --check_det rule)"""
    for fld, v in (("y", y), ("unit", uid), ("k", k), ("cls", det["cls"]), ("D", det["D"]), ("Dest", det["Dest"]),
                   ("rs_idx", det["rs_idx"])):
        assert np.array_equal(Bf[f"{c}_{fld}"].astype(np.int64), np.asarray(v).astype(np.int64)), f"check_det {c} {fld}"
    d = np.abs(Bf[f"{c}_snr0"].astype(np.float64) - det["s0"].astype(np.float64))
    assert d.max() <= 1e-3, f"check_det {c} snr0 max diff {d.max()}"
    return dict(identical=True, snr0_bit_identical=bool(np.array_equal(Bf[f"{c}_snr0"], det["s0"].astype(np.float32))),
                snr0_max_diff=float(d.max()))


CHECKS = {}
if a.check_det and not a.eval_max:
    _B = np.load(a.check_det)
    CHECKS["validation"] = check_det_set(_B, "seen_same", YV, SETS["seen_same"][2][SEL_V], np.full(len(YV), -1), DV)
    log(f"check_det validation vs {a.check_det}: {CHECKS['validation']}")


def load_partial(sd, allowed_missing):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys {unexpected[:5]}"
    assert set(missing) <= allowed_missing, f"missing keys {sorted(set(missing) - allowed_missing)[:5]}"


# ---------------------------------------------------------------- registered self-tests (no training)
if a.stage == "selftest":
    ST = {"modules": MODULES, "checks": CHECKS}
    jb = json.load(open(a.selftest_b_json))
    assert jb["prompt"] == prompt and jb["digits"] == DIG and jb["eos"] == EOS, "prompt / digits / eos differ from B's run"
    ref_b = jb["res"][f"r{a.round}_s{a.seed}"]["cond"]["seen_same"]["acc"]
    jp = json.load(open(a.selftest_p_json))
    ref_p = jp["res"][f"r{a.round}_s{a.seed}"]["cond"]["seen_same"]["overall"]["all"]
    tol = max(0.05, 100 * a.tol_pkts / len(YV))
    # 1. B in the spectral path
    sd = torch.load(a.selftest_b, map_location="cpu", weights_only=False)["state"]
    load_partial(sd, WAVE_KEYS | SKIP)
    _, acc_b, free_b, PF = eval_spec(XFV, YV)
    _, _, _, PR = eval_spec(XFV_RS, YV[DV["rs_idx"]])
    ST["test1_B"] = dict(acc=acc_b, free=free_b, json=ref_b, tol=tol, passed=abs(acc_b - ref_b) <= tol)
    log(f"selftest 1 (B in the spectral path): {ST['test1_B']}")
    # 2. P-aug in the waveform path (qwen_run keys: patch / gain / head -> patch_t / gain_t / head_t; its 1-row
    #    placeholder embedding is not loaded)
    sdp = torch.load(a.selftest_p, map_location="cpu", weights_only=False)["state"]
    ren = {}
    for k_, v_ in sdp.items():
        if k_ == "lm.embed_tokens.weight":
            continue
        if k_.startswith("lm."):
            ren[k_] = v_
        elif k_ in ("patch.weight", "patch.bias", "head.weight", "head.bias"):
            ren[k_.replace("patch.", "patch_t.").replace("head.", "head_t.")] = v_
        elif k_ == "gain":
            ren["gain_t"] = v_
        else:
            raise KeyError(f"unexpected key in the P-aug checkpoint: {k_}")
    load_partial(ren, SPEC_KEYS | SKIP | {"lm.embed_tokens.weight"})
    _, acc_p, LT = eval_wave(XV, YV)
    ST["test2_P"] = dict(acc=acc_p, json=ref_p, tol=tol, passed=abs(acc_p - ref_p) <= tol)
    log(f"selftest 2 (P-aug in the waveform path): {ST['test2_P']}")
    # 3. detector fields of the validation split = B's file (checked above, assert)
    ST["test3_det"] = dict(CHECKS["validation"], passed=True)
    # 4. in-script "ours" on the validation split = the same reading from the per-window files
    po_in = ours_pred(PF, DV["rs_idx"], PR, DV["D"], DV["s0"], LT, F_T)
    Bf, Qf = np.load(a.selftest_b_fresh), np.load(a.selftest_p_fresh)
    for fld in ("y", "unit", "k"):
        assert np.array_equal(Bf[f"seen_same_{fld}"], Qf[f"seen_same_{fld}"]), f"B / P-aug files differ: {fld}"
    assert np.array_equal(Bf["seen_same_y"].astype(np.int64), YV)
    yb_, cb_, Db_ = Bf["seen_same_y"].astype(int), Bf["seen_same_cls"].astype(int), Bf["seen_same_D"].astype(int)
    f_file = np.array([np.mean((cb_[yb_ == t] == 1) & (Db_[yb_ == t] > 0)) for t in range(TX)])
    po_file = ours_pred(Bf["seen_same_probs"], Bf["seen_same_rs_idx"].astype(int), Bf["seen_same_rs_probs"],
                        Bf["seen_same_D"], Bf["seen_same_snr0"], Qf["seen_same_logits"], f_file)
    n_diff_pred = int((po_in != po_file).sum())
    acc_in, acc_file = 100 * float((po_in == YV).mean()), 100 * float((po_file == YV).mean())
    ST["test4_ours"] = dict(acc_in_script=acc_in, acc_files=acc_file, n_pred_differ=n_diff_pred,
                            f_t_equal=bool(np.allclose(f_file, F_T)), tol_pkts=a.tol_pkts,
                            passed=abs(acc_in - acc_file) <= 100 * a.tol_pkts / len(YV) and bool(np.allclose(f_file, F_T)))
    log(f"selftest 4 (ours on the validation split, in script vs files): {ST['test4_ours']}")
    ok = all(ST[k_]["passed"] for k_ in ("test1_B", "test2_P", "test3_det", "test4_ours"))
    ST["passed"] = bool(ok)
    json.dump(ST, open(JSON_OUT, "w"), indent=1)
    log("SELFTEST_PASS" if ok else "SELFTEST_FAIL")
    sys.exit(0 if ok else 1)

# ---------------------------------------------------------------- co-training
opt = torch.optim.Adam(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
WAVE_RNG = np.random.RandomState(a.seed + 13)
ntr = len(y_tr)


def snapshot():
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k not in SKIP}


hist, step, stop, bad, best, best_ep, best_state, best_val, nonfinite = [], 0, False, 0, -1.0, 0, None, None, False
for ep in range(1, a.epochs + 1):
    model.train()
    te = time.time()
    perm_f = np.random.permutation(ntr)            # as qwen_lm_v12.py
    perm_t = WAVE_RNG.permutation(ntr)
    bf_ = [perm_f[i:i + a.bs] for i in range(0, ntr, a.bs)]
    bt_ = [perm_t[i:i + a.bs] for i in range(0, ntr, a.bs)]
    order = [v for pair in zip([("f", b) for b in bf_], [("t", b) for b in bt_]) for v in pair]
    agg = {v: dict(loss=0.0, acc=0, n=0) for v in ("f", "t")}
    gn = torch.tensor(0.0)
    step0 = step
    for view, idx in order:
        if step < a.warmup:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / a.warmup
        opt.zero_grad(set_to_none=True)
        if view == "f":
            xb = torch.from_numpy(XF_TR[idx]).cuda()
            yb = torch.from_numpy(y_tr[idx]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, pos = embed_f(xb, yb)
                ld, le = model.answer_logits(emb, pos)
            loss = sft_loss(ld, le, yb)
            agg["f"]["acc"] += (ld[:, DIG_T].argmax(1) == yb).sum().item()
        else:
            xw = shift_batch(x_tr[idx]) if a.shift_aug else x_tr[idx]
            xb = torch.from_numpy(np.ascontiguousarray(xw, dtype=np.float32)).cuda()
            yb = torch.from_numpy(y_tr[idx]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logit = model.wave(xb)
            out = F.log_softmax(logit.float(), 1)
            loss = F.nll_loss(out, yb)
            agg["t"]["acc"] += (out.argmax(1) == yb).sum().item()
        loss.backward()
        lv = loss.item()
        if not math.isfinite(lv):   # keep the best state found so far (as qwen_lm_v12.py)
            log(f"non-finite loss at step {step + 1} ({view}): stopping, best state so far is kept")
            nonfinite = stop = True
            break
        gn = torch.nn.utils.clip_grad_norm_(train_params, a.clip)
        opt.step()
        step += 1
        agg[view]["loss"] += lv * len(idx)
        agg[view]["n"] += len(idx)
        if step <= 4 or step % 100 == 0:
            log(f"  step {step} ({view}) loss {lv:.4f} {(time.time() - te) / (step - step0):.2f} s/step "
                f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    if nonfinite:   # no validation of a broken model: the best state so far (if any) is kept
        break
    v, *_ = val_all()
    vl = v["loss_f"] + v["loss_t"]
    lr_now = opt.param_groups[0]["lr"]
    if step >= a.warmup:
        sched.step(vl)
    h = dict(epoch=ep, steps=step, lr=lr_now, sec=time.time() - te, grad_norm=float(gn),
             mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, val_loss_sum=vl, **v,
             **{f"train_loss_{k}": (agg[k]["loss"] / agg[k]["n"] if agg[k]["n"] else None) for k in ("f", "t")},
             **{f"train_acc_{k}": (100 * agg[k]["acc"] / agg[k]["n"] if agg[k]["n"] else None) for k in ("f", "t")})
    hist.append(h)
    msg = (f"ep {ep} train f {h['train_loss_f'] or 0:.4f} / {h['train_acc_f'] or 0:.2f}%  t {h['train_loss_t'] or 0:.4f} / "
           f"{h['train_acc_t'] or 0:.2f}%  val f {v['loss_f']:.4f} / {v['acc_f']:.2f}% (free {v['free_f']:.2f})  "
           f"t {v['loss_t']:.4f} / {v['acc_t']:.2f}%  ours {v['acc_ours']:.2f}%  lr {lr_now:.2e}  {h['sec']:.0f}s  "
           f"mem {h['mem_gb']:.1f} GB")
    if v["acc_ours"] > best or best_state is None:
        best, bad, best_ep, best_val = v["acc_ours"], 0, ep, dict(v)
        best_state = snapshot()
        msg += "  * best"
    else:
        bad += 1
    log(msg)
    if stop or bad >= a.patience:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best ours {best:.4f} at epoch {best_ep}")
        break
else:
    log(f"stop at the epoch cap {a.epochs}, best ours {best:.4f} at epoch {best_ep}")
if best_state is None:
    json.dump({"args": vars(a), "history": hist, "error": "no valid state"}, open(JSON_OUT, "w"), indent=1)
    sys.exit(1)
# rounded to bf16 BEFORE the final outputs (as qwen_lm_v12.py): the reported numbers and the saved weights are one model
best_state = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in best_state.items()}
load_partial(best_state, SKIP)
model.eval()
v_best, *_ = val_all()   # the selected state after bf16 rounding (validation split)
log(f"best state (bf16) on the validation split: {v_best}")

# ---------------------------------------------------------------- per-window outputs (qwen_lm_v12.py --stage fresh sets)
nrep = [fdat.check_replica(r, dd, TX, a.dataset) for r in rx_test for dd in (1, 2, 3, 4)]
CHECKS["replica_units"] = len(nrep)
CHECKS["fresh_packets"] = int(sum(n_[1] for n_ in nrep))
assert CHECKS["fresh_packets"] > 0.8 * len(rx_test) * 4 * TX * 100, "fewer fresh packets than expected"
SRC = {"seen_same": (SETS["seen_same"][0], SETS["seen_same"][1], SETS["seen_same"][2], None)}
for c in ("seen_d34", "CR", "CRD"):
    SRC[c] = (SETS[c][0], SETS[c][1], SETS[c][2], fdat.cell_index(SETS[c][2], SETS[c][1]))
    assert SRC[c][3].max() < 100
for c, days in (("CRf", (1, 2)), ("CRDf", (3, 4))):
    parts = [(fdat.load_unit(r, dd, 100, 200, TX, a.dataset), r * 10 + dd) for r in rx_test for dd in days]
    SRC[c] = (np.concatenate([p_[0][0] for p_ in parts]), np.concatenate([p_[0][1] for p_ in parts]).astype(np.int64),
              np.concatenate([np.full(len(p_[0][1]), p_[1]) for p_ in parts]),
              np.concatenate([p_[0][2] for p_ in parts]))
REF_SETS = ("seen_same", "seen_d34")   # the only sets whose accuracy this script prints or stores
OUT, SUMMARY = {}, {}
_Bdet = np.load(a.check_det) if (a.check_det and not a.eval_max) else None
for c, (xc, yc, uc, kc) in SRC.items():
    sel = subset(len(yc))
    xc, yc, uc = xc[sel], yc[sel], uc[sel]   # detector on the arrays as loaded (as qwen_lm_v12 --stage fresh)
    kc = (kc[sel] if kc is not None else np.full(len(yc), -1))
    det = detect(xc)
    _, _, _, PF = eval_spec(to_freq(xc), yc)
    _, _, _, PR = eval_spec(to_freq(det["xr"]), yc[det["rs_idx"]])
    _, _, LT = eval_wave(xc, yc)
    if _Bdet is not None:
        CHECKS[c] = check_det_set(_Bdet, c, yc, uc, kc, det)
    SUMMARY[c] = dict(n=int(len(yc)), cls=np.bincount(det["cls"], minlength=3).tolist(),
                      flagged=int((det["s0"] < a.flag_db).sum()))
    if c in REF_SETS:
        po = ours_pred(PF, det["rs_idx"], PR, det["D"], det["s0"], LT, F_T)
        SUMMARY[c].update(acc_spectral=100 * float((PF.argmax(1) == yc).mean()),
                          acc_waveform=100 * float((LT.argmax(1) == yc).mean()),
                          acc_ours=100 * float((po == yc).mean()))
    log(f"outputs {c}: {SUMMARY[c]}")
    OUT.update({f"{c}_probs": PF.astype(np.float32), f"{c}_logits": LT.astype(np.float32),
                f"{c}_y": yc.astype(np.int8), f"{c}_unit": uc.astype(np.int16), f"{c}_k": np.asarray(kc).astype(np.int16),
                f"{c}_snr0": det["s0"].astype(np.float32), f"{c}_cls": det["cls"].astype(np.int8),
                f"{c}_D": det["D"].astype(np.int16), f"{c}_Dest": det["Dest"].astype(np.int16),
                f"{c}_rs_idx": det["rs_idx"].astype(np.int32), f"{c}_rs_probs": np.asarray(PR, np.float32)})
INFO = dict(modules=MODULES, checks=CHECKS, T=rse.T_REF, flag_db=a.flag_db, exempt=a.exempt, f_t_validation=F_T.tolist(),
            resync_rule=dict(thr=rse.THR, min_run=rse.MIN_RUN, tol=rse.TOL, agree=rse.AGREE), smoke=SMOKE)
np.savez_compressed(NPZ_OUT, info=np.array(json.dumps(INFO)), **OUT)
log(f"per-window outputs -> {NPZ_OUT}")
json.dump({"args": vars(a), "prompt": prompt, "segments": [len(s) for s in SEGS], "digits": DIG, "eos": EOS,
           "model": dict(H=model.H, emb_rms=model.emb_rms, tied=model.tied, params=n_par,
                         trainable=sum(q.numel() for q in train_params)),
           "n_train": int(ntr), "n_val": int(len(YV)), "history": hist, "best_epoch": best_ep, "best_val": best_val,
           "best_val_bf16": v_best, "sets": SUMMARY, "info": INFO,
           "shift_aug": dict(SA, p=a.shift_aug, smin=a.shift_min, smax=a.shift_max)},
          open(JSON_OUT, "w"), indent=1)
wpath = os.path.join(a.workdir, "weights", f"{TAG}.pt")
if SMOKE:
    log("smoke: weights not written")
else:
    try:   # weights last: results are already on disk if this large write fails
        torch.save({"state": best_state, "args": vars(a), "epoch": best_ep}, wpath)
        log(f"saved best (epoch {best_ep}) to {wpath} (bf16)")
    except Exception as e:   # noqa: BLE001
        log(f"WARNING: saving weights failed: {e!r}")
log("DONE")
