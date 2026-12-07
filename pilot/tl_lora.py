"""Experiment 56 (pre-registered in 千问实验记录.md, 2026-12-03 ~23:54; user "我们的模型目前只能识别wifi信号吗你先直接用shen文章里写的
准确率做对比，看看我们的模型准确率能达到多少"): TA's recipe on Shen's LoRa dataset (tmc_dataset), Shen's heterogeneous protocol.
Data: lora_pack.py's arrays (devices 31-40 -> 0-9; train packets 0-799 of the train files, test packets 100-199 of the
test files; 8192 complex samples of the preamble at 1 MHz), as the October reproduction (shen_lora.py).
Protocol: train on rtl_1, pluto_1, b200_1, b200_mini_1, b210_1 (40,000 packets), 90 / 10 split after
np.random.seed(seed) + permutation (as shen_lora.py); test on all 20 receivers.
Model TA-L = small_run's TinyB with a LoRa front end: RMS normalisation per packet; 8192-point FFT, fftshift, the
central 2048 bins (+-125 kHz), / sqrt(8192), re / im; Conv1d(2, 64, 128, stride 64) -> 31 tokens; LayerNorm (no affine)
x gain + learnable positions; 4 pre-norm Transformer layers (d 64, 4 heads, FF 256, GELU, dropout 0.1); final
LayerNorm, mean over tokens, Linear -> 10. 219,147 parameters.
Arms: TLA = TA's shift augmentation scaled to the window (p 0.5, |s| uniform integer 96-625, random sign, zero padding,
power renormalised; RandomState(seed + 7)); TL0 = no augmentation.
Training (TA's rule): Adam 1e-3, batch 128, linear warm-up 200 steps, ReduceLROnPlateau(0.1, patience 5, min 1e-6) on the
validation loss after the warm-up, early stopping 10 epochs, at most 200 epochs, best validation loss kept.
Self-checks (stop if one fails): torch front end vs numpy reference (<= 1e-4); 219,147 parameters; 800 packets per device
in every train file and 100 in every test file.
Output (never overwritten): <out>/tl_<arm>_<config>_s<seed>.json (per-receiver accuracy, history) and probs_....npz.
usage: python tl_lora.py --arm TLA --seed 0 --data ~/rffi_data/lora_npy --out runs/exp56
"""
import argparse
import json
import math
import os
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["TLA", "TL0"], required=True)
p.add_argument("--config", choices=["hetero"], default="hetero")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
p.add_argument("--max_epochs", type=int, default=200)
p.add_argument("--selfcheck_only", action="store_true")
a = p.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CONFIGS = {"hetero": ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]}
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
N, KEEP0, KEEP = 8192, 3072, 2048
TAG = f"tl_{a.arm}_{a.config}_s{a.seed}{'_smoke' if a.max_steps else ''}"
os.makedirs(a.out, exist_ok=True)
assert not os.path.exists(os.path.join(a.out, TAG + ".json")) or a.selfcheck_only, "json exists: not overwritten"
t0 = time.time()


def log(msg):
    print(f"[tl_lora {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load(stem):
    return np.load(os.path.join(a.data, stem + ".npy")), np.load(os.path.join(a.data, stem + "_y.npy")).astype(np.int64)


def front_np(x):
    """numpy reference: x (B, 8192) complex -> (B, 2, 2048) float"""
    x = x.astype(np.complex128)
    x = x / np.sqrt((np.abs(x) ** 2).mean(1, keepdims=True))
    X = np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)[:, KEEP0:KEEP0 + KEEP] / math.sqrt(N)
    return np.stack([X.real, X.imag], 1)


def front(x):
    """torch: x (B, 8192) complex64 on DEV -> (B, 2, 2048) float32"""
    x = x / torch.sqrt((x.abs() ** 2).mean(1, keepdim=True))
    X = torch.fft.fftshift(torch.fft.fft(x, dim=1), dim=1)[:, KEEP0:KEEP0 + KEEP] / math.sqrt(N)
    return torch.stack([X.real, X.imag], 1).float()


class TinyL(nn.Module):
    """small_run's TinyB with the LoRa front end (Conv1d kernel 128, stride 64 -> 31 tokens)"""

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

    def forward(self, x):
        t = self.in_norm(self.patch(front(x)).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


# ---------------------------------------------------------------- data
np.random.seed(a.seed)
torch.manual_seed(a.seed)
tr = [load(f"{rx}_train") for rx in CONFIGS[a.config]]
for (x_, y_), rx in zip(tr, CONFIGS[a.config]):
    assert x_.shape == (8000, N) and np.array_equal(np.bincount(y_, minlength=10), np.full(10, 800)), (rx, x_.shape)
X = np.concatenate([t[0] for t in tr]).astype(np.complex64)
Y = np.concatenate([t[1] for t in tr])
del tr
perm = np.random.permutation(len(Y))
n_tr = round(0.9 * len(Y))
i_tr, i_va = perm[:n_tr], perm[n_tr:]
log(f"device {DEV}, torch {torch.__version__}; train {CONFIGS[a.config]}: {n_tr} train / {len(i_va)} val packets")

chk = {}
xs = X[i_va[:200]]
with torch.no_grad():
    ft = front(torch.from_numpy(xs).to(DEV)).cpu().numpy()
chk["front"] = float(np.abs(ft - front_np(xs)).max())
model = TinyL().to(DEV)
n_par = sum(q.numel() for q in model.parameters())
chk["params"] = n_par
log(f"self-check front end vs numpy (<= 1e-4): {chk['front']:.2e}; parameters (219147): {n_par}")
assert chk["front"] <= 1e-4 and n_par == 219147, "self-check failed: stop"
if a.selfcheck_only:
    log("self-check only: done")
    raise SystemExit(0)

SA_RNG = np.random.RandomState(a.seed + 7)
SA = {"seen": 0, "shifted": 0}


def shift_batch(x):
    """TA's shift augmentation, |s| scaled to 8192 samples (96-625), zero padding, unit mean power"""
    x = x.copy()
    pick = np.nonzero(SA_RNG.rand(len(x)) < 0.5)[0]
    for i in pick:
        s_ = int(SA_RNG.randint(96, 626)) * (1 if SA_RNG.rand() < 0.5 else -1)
        y_ = np.zeros_like(x[i])
        if s_ > 0:
            y_[s_:] = x[i, :N - s_]
        else:
            y_[:N + s_] = x[i, -s_:]
        x[i] = y_ / np.sqrt((np.abs(y_.astype(np.complex128)) ** 2).mean())
    SA["seen"] += len(x)
    SA["shifted"] += len(pick)
    return x


def run_eval(x, y, bs=512):
    model.eval()
    tot, cor, probs = 0.0, 0, []
    with torch.no_grad():
        for i in range(0, len(y), bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEV)
            yb = torch.from_numpy(y[i:i + bs]).to(DEV)
            lo = F.log_softmax(model(xb)[1], 1)
            tot += F.nll_loss(lo, yb, reduction="sum").item()
            cor += (lo.argmax(1) == yb).sum().item()
            probs.append(lo.exp().cpu().numpy())
    return tot / len(y), 100.0 * cor / len(y), np.concatenate(probs)


opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
x_va, y_va = X[i_va], Y[i_va]
hist, best, bad, step, stop, best_state, best_ep = [], float("inf"), 0, 0, False, None, 0
for ep in range(1, a.max_epochs + 1):
    model.train()
    te = time.time()
    order = i_tr[np.random.permutation(len(i_tr))]
    tl, tc, tn = 0.0, 0, 0
    for i in range(0, len(order), 128):
        idx = np.sort(order[i:i + 128])
        xb = X[idx]
        if a.arm == "TLA":
            xb = shift_batch(xb)
        xb, yb = torch.from_numpy(np.ascontiguousarray(xb)).to(DEV), torch.from_numpy(Y[idx]).to(DEV)
        if step < 200:
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (step + 1) / 200
        opt.zero_grad(set_to_none=True)
        out = F.log_softmax(model(xb)[1], 1)
        loss = F.nll_loss(out, yb)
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
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now, sec=time.time() - te))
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

# ---------------------------------------------------------------- evaluation on the 20 receivers
model.load_state_dict(best_state)
del X
acc, P = {}, {}
for rx in TEST:
    xt, yt = load(f"{rx}_test")
    assert xt.shape == (1000, N) and np.array_equal(np.bincount(yt, minlength=10), np.full(10, 100)), (rx, xt.shape)
    _, ac, pr = run_eval(xt.astype(np.complex64), yt)
    acc[rx] = dict(acc=ac, train=rx in CONFIGS[a.config])
    P[f"{rx}_probs"], P[f"{rx}_y"] = pr.astype(np.float16), yt.astype(np.int8)
un = [v["acc"] for k, v in acc.items() if not v["train"]]
log("test: " + " ".join(f"{k} {v['acc']:.1f}{'*' if v['train'] else ''}" for k, v in acc.items()) + f" | unseen mean {np.mean(un):.2f}")
np.savez_compressed(os.path.join(a.out, f"probs_{TAG}.npz"), **P)
json.dump(dict(args=vars(a), device=DEV, torch=torch.__version__, params=n_par, selfcheck=chk, history=hist, best_epoch=best_ep,
               shift_aug=SA, acc=acc, minutes=(time.time() - t0) / 60), open(os.path.join(a.out, TAG + ".json"), "w"), indent=1)
log("DONE")
