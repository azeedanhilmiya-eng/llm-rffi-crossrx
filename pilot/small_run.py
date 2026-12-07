"""Experiment 46 = M1 (pre-registered in 千问实验记录.md, 2026-12-03, before this code was written; user
"让网络比 B 和 C"): a small frequency-axis CNN (about 0.1 M parameters) on experiment 45's B or C input, trained with
the shift augmentation of experiments 28 / 33, on the authors' ManyRx protocol. Harness copied from qwen_run_v5.py
(data, training rule, evaluation sets, probs file, json); the model and the front end are new.
Front end (torch, float64 on the GPU, per batch, AFTER the augmentation): CFO removal from the lag-20 / lag-80
autocorrelation phases weighted by their normalised magnitudes; 256-point FFT, in-band k = -84..84; adjacent products
P_k = W(k+1)W*(k) (arm C: times exp(-j theta), theta = angle(sum P)), unit-normalised (|P| + 1e-3 mean|P|);
adjacent log10-power differences. Input 3 x 168 (re U, im U, dlogp); scalars: arm B f_hat / 20 (kHz); arm C f_hat / 20,
cos theta, sin theta. Definitions = exp45_m0.py's cfo_remove / feat_spec; self-check: max |torch - numpy| <= 1e-4 on
2000 validation packets for both arms (stop otherwise).
Network: BatchNorm(3) -> Conv1d(3, W, 5) BN GELU -> 3 residual blocks (two Conv1d(W, W, 5) with BN, dilation 1 / 2 / 4)
-> Conv1d(W, W, 4, stride 4) BN GELU (168 -> 42) -> flatten + scalars -> dropout 0.1 -> Linear(., 10). W = 48.
Training (authors' rule): Adam lr 1e-3, batch 128, ReduceLROnPlateau 0.1 / 5 / 1e-6 on validation loss, early stop
after 10 epochs without improvement, at most 200 epochs, best state by validation loss; fp32. Shift augmentation
p 0.5, |s| 3..20, sign +/- 1/2, zero padding, power renormalised, np.random.RandomState(seed + 7) (qwen_run_v5).
Outputs in --workdir: small<ARM>_w<W>_saug_r<round>_s<seed>.json (history, per-condition accuracy, zero-padded test
shifts of the CR set, params) and probs_<same>.npz (probs, label, unit, cond as qwen_run_v5); weights/<same>.pt.
usage (in R, PYTHONPATH=$R/baselines/_shims): python small_run.py --code IBRFF_DIR --workdir DIR --arm B --round 0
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
p.add_argument("--arm", required=True, choices=["B", "C"])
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

TX, RX = 10, 32
TAG = f"small{a.arm}_w{a.width}_saug_r{a.round}_s{a.seed}"
DEV = "cuda"
t0 = time.time()
assert not os.path.exists(os.path.join(a.workdir, f"{TAG}.json")) or a.selfcheck_only, "json exists: not overwritten"


def log(msg):
    print(f"[small_run {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- front end (torch) and its numpy reference
FS = 25e6
NN_T = torch.arange(256, dtype=torch.float64, device=DEV)
IB = torch.arange(128 - 84, 128 + 85, device=DEV)


def frontend(x, arm):
    """x (B, 2, 256) float tensor on the GPU -> features (B, 3, 168) float32, scalars (B, 1 or 3) float32"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    c20 = (z[:, 20:] * z[:, :-20].conj()).sum(1)
    r20 = c20.abs() / torch.sqrt((z[:, :-20].abs() ** 2).sum(1) * (z[:, 20:].abs() ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * z[:, :-80].conj()).sum(1)
    r80 = c80.abs() / torch.sqrt((z[:, :-80].abs() ** 2).sum(1) * (z[:, 80:].abs() ** 2).sum(1) + 1e-300)
    om = (r20 * torch.angle(c20) / 20 + r80 * torch.angle(c80) / 80) / (r20 + r80 + 1e-12)
    zc = z * torch.exp(-1j * om[:, None] * NN_T)
    W = torch.fft.fftshift(torch.fft.fft(zc, dim=1), dim=1)[:, IB]
    P = W[:, 1:] * W[:, :-1].conj()
    th = torch.angle(P.sum(1))
    if arm == "C":
        P = P * torch.exp(-1j * th)[:, None]
    U = P / (P.abs() + 1e-3 * P.abs().mean(1, keepdim=True))
    pw = W.abs() ** 2
    lp = torch.log10(pw / pw.mean(1, keepdim=True) + 1e-6)
    feats = torch.stack([U.real, U.imag, lp[:, 1:] - lp[:, :-1]], 1).float()
    fk = om * FS / (2 * math.pi) / 1e3
    sc = torch.stack([fk / 20], 1) if arm == "B" else torch.stack([fk / 20, torch.cos(th), torch.sin(th)], 1)
    return feats, sc.float()


def np_reference(x, arm):
    """exp45_m0.py's cfo_remove + feat_spec (copied verbatim), for the self-check"""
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
    th = np.angle(P.sum(1))
    if arm == "C":
        P = P * np.exp(-1j * th)[:, None]
    U = P / (np.abs(P) + 1e-3 * np.abs(P).mean(1, keepdims=True))
    pw = np.abs(W) ** 2
    lp = np.log10(pw / pw.mean(1, keepdims=True) + 1e-6)
    return np.concatenate([U.real, U.imag, lp[:, 1:] - lp[:, :-1]], 1), om * FS / (2 * np.pi) / 1e3, th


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


class SpecNet(nn.Module):
    def __init__(self, arm, w=48, dr=0.1, n_cls=TX):
        super().__init__()
        self.arm = arm
        self.inp = nn.Sequential(nn.BatchNorm1d(3), nn.Conv1d(3, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU())
        self.blocks = nn.Sequential(Res(w, 1), Res(w, 2), Res(w, 4))
        self.down = nn.Sequential(nn.Conv1d(w, w, 4, stride=4), nn.BatchNorm1d(w), nn.GELU())
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(w * 42 + (1 if arm == "B" else 3), n_cls)

    def forward(self, x):
        f, s = frontend(x, self.arm)
        h = self.down(self.blocks(self.inp(f))).flatten(1)
        h = torch.cat([h, s], 1)
        return h, self.head(self.drop(h))


# ---------------------------------------------------------------- data (authors' functions)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset("ManyRx", rx_train, [1, 2], TX, "non_equalized", True, a.seed)
log(f"train rx {rx_train} test rx {rx_test} train {x_tr.shape} val {x_va.shape}")

# self-check: torch front end == exp45 numpy definition (both arms)
xs = np.ascontiguousarray(x_va[:2000], dtype=np.float32)
chk = {}
for arm in ("B", "C"):
    with torch.no_grad():
        ft, st = frontend(torch.from_numpy(xs).to(DEV), arm)
    fn, fk, th = np_reference(xs, arm)
    sn = np.stack([fk / 20] if arm == "B" else [fk / 20, np.cos(th), np.sin(th)], 1)
    chk[arm] = dict(feat=float(np.abs(ft.reshape(len(xs), -1).cpu().numpy() - fn).max()),
                    scal=float(np.abs(st.cpu().numpy() - sn).max()))
log(f"self-check front end vs exp45 numpy (max |diff|, need <= 1e-4): {chk}")
assert all(v["feat"] <= 1e-4 and v["scal"] <= 1e-4 for v in chk.values()), "front-end self-check failed: stop"
if a.selfcheck_only:
    log("self-check only: done")
    sys.exit(0)

DL = torch.utils.data.DataLoader
TD = torch.utils.data.TensorDataset
train_loader = DL(TD(torch.Tensor(x_tr), torch.Tensor(y_tr)), batch_size=a.bs, shuffle=True)
val_loader = DL(TD(torch.Tensor(x_va), torch.Tensor(y_va)), batch_size=a.eval_bs, shuffle=False)
model = SpecNet(a.arm, a.width, a.dropout).to(DEV)
n_par = sum(q.numel() for q in model.parameters())
log(f"SpecNet arm {a.arm} width {a.width}: {n_par} parameters, torch {torch.__version__}")
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
wpath = os.path.join(a.workdir, "weights", f"{TAG}.pt")


def run_eval(loader):
    model.eval()
    tot, cor, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEV), yb.long().to(DEV)
            out = F.log_softmax(model(xb)[1], 1)
            tot += F.nll_loss(out, yb, reduction="sum").item()
            cor += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot / n, 100.0 * cor / n


SA = {"seen": 0, "shifted": 0, "calls": 0}
SA_RNG = np.random.RandomState(a.seed + 7)


def shift_batch(xb):
    """qwen_run_v5's shift_batch, unchanged"""
    x = xb.numpy().copy()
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
    if SA["calls"] <= 2:
        log(f"  shift_aug check: {len(pick)}/{len(x)} shifted; mean power after {float((x ** 2).sum((1, 2)).mean() / n):.4f}")
    return torch.from_numpy(x)


# ---------------------------------------------------------------- training (authors' rule)
hist, best, bad, step, stop = [], float("inf"), 0, 0, False
best_state, best_ep = None, 0
for ep in range(1, a.epochs + 1):
    model.train()
    te = time.time()
    tl, tc, tn = 0.0, 0, 0
    for xb, yb in train_loader:
        if a.shift_aug:
            xb = shift_batch(xb)
        xb, yb = xb.to(DEV), yb.long().to(DEV)
        opt.zero_grad(set_to_none=True)
        out = F.log_softmax(model(xb)[1], 1)
        loss = F.nll_loss(out, yb)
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
    sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now,
                     sec=time.time() - te))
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


def predict_probs(x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            out.append(torch.softmax(o, 1).cpu().numpy())
    return np.concatenate(out)


U = {(r, d): load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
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
for ci, c in enumerate(dfe.CONDS):
    x, y, uid = sets[c]
    pr = predict_probs(x)
    pred = pr.argmax(1)
    entry["cond"][c] = dict(overall=dfe.by_model(pred == y, uid), units=dfe.unit_table(pred, y, uid))
    P.append(pr.astype(np.float16)), Y.append(y.astype(np.int8)), UI.append(uid.astype(np.int16))
    CI.append(np.full(len(y), ci, np.int8))
np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), probs=np.concatenate(P), label=np.concatenate(Y),
                    unit=np.concatenate(UI), cond=np.concatenate(CI), cond_names=np.array(dfe.CONDS))
log("eval " + " ".join(f"{c} {entry['cond'][c]['overall']['all']:.2f}" for c in dfe.CONDS))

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
