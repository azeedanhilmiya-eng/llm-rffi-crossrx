"""Experiment 65 (pre-registered in 千问实验记录.md, 2026-12-04 18:0x; user "去lora上测一下"): OPS on Shen's LoRa dataset,
heterogeneous protocol. Derived from tl_lora.py (experiment 56, never run); differences are listed here.
Data: lora_spec_pack.py's arrays (front end of tl_lora.py done offline in float64, stored float16): (n, 2, 2048) = re / im of
the central 2048 bins of fftshift(fft(rms-normalised 8192-sample preamble)) / sqrt(8192); signed bins k = -1024..1023.
Protocol (as tl_lora.py): train rtl_1, pluto_1, b200_1, b200_mini_1, b210_1 (40,000 packets); np.random.seed(seed) +
permutation, 90 / 10 train / validation; test the 20 receivers (100 packets per device).
Model TinyL (tl_lora.py's, front end removed because the input is already the spectrum): Conv1d(2, 64, 128, stride 64) ->
31 tokens; LayerNorm (no affine) x gain + learnable positions; 4 pre-norm Transformer layers (d 64, 4 heads, FF 256, GELU,
dropout 0.1); final LayerNorm, mean over tokens, Linear -> 10. 219,147 parameters.
Arms (all with --wd 1e-4 --label_smooth 0.1 in experiment 65):
  T0  no augmentation.
  TA  circular-shift augmentation: p 0.5, |s| uniform integer 96-625, random sign, RandomState(seed + 7); applied as the
      linear phase exp(-j 2 pi k s / 8192) on the kept bins (= np.roll(z, s) of the 8192-sample packet).
  O   orbit pooling (OPS): the same body on the 9 phase-ramped copies, S = {-640, -480, ..., 640}, features averaged, then
      the head; per-branch cross-entropy of head(h_s) added with weight --orbit_lambda (1.0); no augmentation.
Label smoothing: (1 - e) NLL + e x uniform cross-entropy on the pooled output (small_run15.py's orbit_extra).
Training (TA's rule): Adam 1e-3 (weight decay --wd), batch 128, linear warm-up 200 steps, ReduceLROnPlateau(0.1, patience 5,
min 1e-6) on the validation loss after the warm-up, early stopping 10 epochs, at most 200 epochs, best validation loss kept.
Self-checks (stop if one fails): 219,147 parameters; phase ramp == spectrum of the circularly shifted packet (random complex
signals, s = 160, -480, 625, <= 1e-4); 800 packets per device in every train file and 100 in every test file.
Output (never overwritten): <out>/lora_<arm>R_hetero_s<seed>.json (per-receiver accuracy, history) and probs_....npz.
usage: python lora_run.py --arm O --seed 0 --data DATA --out runs/exp65 --wd 1e-4 --label_smooth 0.1
"""
import argparse
import json
import math
import os
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["T0", "TA", "O"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--label_smooth", type=float, default=0.0)
p.add_argument("--orbit_lambda", type=float, default=1.0)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
p.add_argument("--max_epochs", type=int, default=200)
p.add_argument("--selfcheck_only", action="store_true")
a = p.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
N, K0, K = 8192, 3072, 2048
ORBIT = [-640, -480, -320, -160, 0, 160, 320, 480, 640]
TAG = f"lora_{a.arm}{'R' if (a.wd or a.label_smooth) else ''}_hetero_s{a.seed}{'_smoke' if a.max_steps else ''}"
os.makedirs(a.out, exist_ok=True)
assert not os.path.exists(os.path.join(a.out, TAG + ".json")) or a.selfcheck_only, "json exists: not overwritten"
t0 = time.time()
KB = torch.arange(K, device=DEV, dtype=torch.float64) - K // 2        # signed bins -1024..1023


def log(msg):
    print(f"[lora_run {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load(stem):
    return np.load(os.path.join(a.data, stem + ".npy")), np.load(os.path.join(a.data, stem + "_y.npy")).astype(np.int64)


def rotate(S, s):
    """S (n, 2, K) float32, s (n,) or (m,) shifts in samples -> circular shift by s as a linear phase on the kept bins"""
    ph = -2 * math.pi * s.to(torch.float64)[:, None] * KB[None, :] / N
    c, s_ = torch.cos(ph).float(), torch.sin(ph).float()
    re, im = S[..., 0, :], S[..., 1, :]
    return torch.stack([re * c - im * s_, re * s_ + im * c], -2)


class TinyL(nn.Module):
    """tl_lora.py's TinyL without the front end (the input is the spectrum)"""

    def __init__(self, d=64, layers=4, heads=4, ff=256, dr=0.1, n_cls=10):
        super().__init__()
        self.patch = nn.Conv1d(2, d, kernel_size=128, stride=64)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, 31, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)
        self.branch_logits = None

    def body(self, S):
        t = self.in_norm(self.patch(S).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

    def forward(self, S):
        h = self.body(S)
        return h, self.head(self.drop(h))


class TinyLO(TinyL):
    """orbit pooling over circular shifts (same initial weights as TinyL: nothing else is drawn)"""

    def __init__(self, shifts, **kw):
        super().__init__(**kw)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)

    def forward(self, S):
        n, m = S.shape[0], len(self.shifts)
        ph = -2 * math.pi * self.shifts[:, None] * KB[None, :] / N                    # (m, K)
        c, s_ = torch.cos(ph).float()[None], torch.sin(ph).float()[None]
        re, im = S[:, 0:1], S[:, 1:2]                                               # (n, 1, K)
        Sm = torch.stack([re * c - im * s_, re * s_ + im * c], 2)                    # (n, m, 2, K)
        H = self.body(Sm.reshape(n * m, 2, K)).reshape(n, m, -1)
        h = H.mean(1)
        if self.training:
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))


# ---------------------------------------------------------------- self-checks that need no data
chk = {}
g = torch.Generator(device="cpu").manual_seed(1234)
z = torch.complex(torch.randn(3, N, generator=g, dtype=torch.float64), torch.randn(3, N, generator=g, dtype=torch.float64)).to(DEV)


def spec(z_):
    X = torch.fft.fftshift(torch.fft.fft(z_, dim=1), dim=1)[:, K0:K0 + K] / math.sqrt(N)
    return torch.stack([X.real, X.imag], 1).float()


S0 = spec(z)
chk["ramp_vs_roll"] = max(float((rotate(S0, torch.full((3,), float(s), device=DEV)) - spec(torch.roll(z, s, 1))).abs().max())
                          for s in (160, -480, 625))
torch.manual_seed(a.seed)
model = (TinyLO(ORBIT) if a.arm == "O" else TinyL()).to(DEV)
n_par = sum(q.numel() for q in model.parameters())
chk["params"] = n_par
log(f"device {DEV}, torch {torch.__version__}; self-check ramp vs roll (<= 1e-4): {chk['ramp_vs_roll']:.2e}; parameters (219147): {n_par}")
assert chk["ramp_vs_roll"] <= 1e-4 and n_par == 219147, "self-check failed: stop"

# ---------------------------------------------------------------- data (same order of random draws as tl_lora.py)
np.random.seed(a.seed)
tr = [load(f"{rx}_train") for rx in TRAIN]
for (x_, y_), rx in zip(tr, TRAIN):
    assert x_.shape == (8000, 2, K) and np.array_equal(np.bincount(y_, minlength=10), np.full(10, 800)), (rx, x_.shape)
X = torch.from_numpy(np.concatenate([t[0] for t in tr])).to(DEV)          # float16 on the GPU
Y = np.concatenate([t[1] for t in tr])
del tr
perm = np.random.permutation(len(Y))
n_tr = round(0.9 * len(Y))
i_tr, i_va = perm[:n_tr], perm[n_tr:]
chk["split"] = [int(n_tr), int(len(i_va))]
log(f"train {TRAIN}: {n_tr} train / {len(i_va)} val packets")
if a.selfcheck_only:
    log("self-check only: done")
    raise SystemExit(0)

SA_RNG = np.random.RandomState(a.seed + 7)
SA = {"seen": 0, "shifted": 0}


def shift_batch(xb):
    """TA: circular shift with probability 0.5, |s| in 96-625, random sign (linear phase on the kept bins)"""
    n = xb.shape[0]
    pick = SA_RNG.rand(n) < 0.5
    s = np.zeros(n)
    for i in np.nonzero(pick)[0]:
        s[i] = int(SA_RNG.randint(96, 626)) * (1 if SA_RNG.rand() < 0.5 else -1)
    SA["seen"] += n
    SA["shifted"] += int(pick.sum())
    return rotate(xb, torch.from_numpy(s).to(DEV))


def run_eval(Xe, ye, bs=256):
    model.eval()
    tot, cor, probs = 0.0, 0, []
    with torch.no_grad():
        for i in range(0, len(ye), bs):
            xb = Xe[i:i + bs].float()
            yb = torch.from_numpy(ye[i:i + bs]).to(DEV)
            lo = F.log_softmax(model(xb)[1], 1)
            tot += F.nll_loss(lo, yb, reduction="sum").item()
            cor += (lo.argmax(1) == yb).sum().item()
            probs.append(lo.exp().cpu().numpy())
    return tot / len(ye), 100.0 * cor / len(ye), np.concatenate(probs)


opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
x_va, y_va = X[torch.from_numpy(i_va).to(DEV)], Y[i_va]
hist, best, bad, step, stop, best_state, best_ep, OL = [], float("inf"), 0, 0, False, None, 0, []
for ep in range(1, a.max_epochs + 1):
    model.train()
    te = time.time()
    order = i_tr[np.random.permutation(len(i_tr))]
    tl, tc, tn = 0.0, 0, 0
    for i in range(0, len(order), 128):
        idx = np.sort(order[i:i + 128])
        xb = X[torch.from_numpy(idx).to(DEV)].float()
        if a.arm == "TA":
            xb = shift_batch(xb)
        yb = torch.from_numpy(Y[idx]).to(DEV)
        if step < 200:
            for g_ in opt.param_groups:
                g_["lr"] = 1e-3 * (step + 1) / 200
        opt.zero_grad(set_to_none=True)
        out = F.log_softmax(model(xb)[1], 1)
        loss = F.nll_loss(out, yb)
        if a.label_smooth:
            loss = loss + a.label_smooth * (-(out.mean(1)).mean() - F.nll_loss(out, yb))
        if a.arm == "O":
            lb = F.log_softmax(model.branch_logits, -1)
            reg = -lb.gather(2, yb[:, None, None].expand(-1, lb.shape[1], 1)).mean()
            OL.append(float(reg))
            loss = loss + a.orbit_lambda * reg
        loss.backward()
        opt.step()
        step += 1
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")
        tl += loss.item() * len(yb)
        tc += (out.argmax(1) == yb).sum().item()
        tn += len(yb)
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    vl, va, _ = run_eval(x_va, y_va)
    lr_now = opt.param_groups[0]["lr"]
    if step >= 200:
        sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now, sec=time.time() - te,
                     orbit_loss=float(np.mean(OL)) if OL else None))
    OL = []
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
if a.arm == "TA":
    log(f"shift augmentation: {SA['shifted']} of {SA['seen']} shifted")

# ---------------------------------------------------------------- evaluation on the 20 receivers
model.load_state_dict(best_state)
del X
acc, P = {}, {}
for rx in TEST:
    xt, yt = load(f"{rx}_test")
    assert xt.shape == (1000, 2, K) and np.array_equal(np.bincount(yt, minlength=10), np.full(10, 100)), (rx, xt.shape)
    _, ac, pr = run_eval(torch.from_numpy(xt).to(DEV), yt)
    acc[rx] = dict(acc=ac, train=rx in TRAIN)
    P[f"{rx}_probs"], P[f"{rx}_y"] = pr.astype(np.float16), yt.astype(np.int8)
un = [v["acc"] for v in acc.values() if not v["train"]]
log("test: " + " ".join(f"{k} {v['acc']:.1f}{'*' if v['train'] else ''}" for k, v in acc.items()) + f" | unseen mean {np.mean(un):.2f}")
np.savez_compressed(os.path.join(a.out, f"probs_{TAG}.npz"), **P)
json.dump(dict(args=vars(a), device=DEV, torch=torch.__version__, params=n_par, selfcheck=chk, history=hist, best_epoch=best_ep,
               shift_aug=SA, orbit=ORBIT if a.arm == "O" else None, acc=acc, unseen_mean=float(np.mean(un)),
               minutes=(time.time() - t0) / 60), open(os.path.join(a.out, TAG + ".json"), "w"), indent=1)
log("DONE")
