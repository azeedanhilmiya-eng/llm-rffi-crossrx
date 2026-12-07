"""exp81_measure.py (2026-12-05 21:3x; experiment 81, pre-registered in 千问实验记录.md at 21:16, amended 21:24; user
"Register it"). Inference only, no training.

For every fold 0..3 of ManyRx (seed 2023, the folds of experiment 80):
  * the four models of experiment 80 (B0 plain TinyB, B1 = B0 + M1a, B2 = B0 + M2, B3 = B0 + M1a + M2), weights from
    runs/exp80w/ManyRx/weights; V0: the clean predictions on seen_same / CR / CRD must reproduce the saved probs;
  * the 15 parameters of exp81_dirs.estimate on every window of the 32 receivers, days 1-2; link (receiver, transmitter)
    means; two-way decomposition over the fold's training receivers (gap g, device d, rho per direction); V2 checks on up to
    4000 windows of the training receivers with scale-R draws;
  * scale R and W draws for the seen_same windows (2 draws each; R: RandomState(81000 + 100 fold + k), W: RandomState(81000
    + 100 fold + 50 + k), noise of N: RandomState(81000 + 100 fold + 90 + 2 k + (scale == W)), the same noise for N and ALL);
  * predictions (argmax, int8) of the four models on the seen_same windows changed along each direction alone and along all
    seven (ALL).
Outputs in --out (never overwritten): exp81_links.npz (link means / counts of all 32 receivers, days 1-2),
exp81_r{fold}.npz (labels, units, clean and changed predictions, applicability masks, the parameter changes) and
exp81_r{fold}.json (decomposition, V0, V2, timing). --smoke: fold 0, 600 windows, 1 draw, into --out/smoke.
The model classes are copied verbatim from small_run23.py (ea597844); exp80_modules2.py (b81385da) is imported.
usage (in the project root on the server): python pilot/exp81_measure.py --code baselines/train/IB-RFF
       --w runs/exp80w/ManyRx --out runs/exp81
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--w", required=True)
p.add_argument("--out", required=True)
p.add_argument("--smoke", action="store_true")
p.add_argument("--bs", type=int, default=1024)
a = p.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
from utils.load_data import load_single_dataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import exp81_dirs as XD  # noqa: E402
import exp80_modules2 as E80  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(a.out, "smoke") if a.smoke else a.out
os.makedirs(OUT, exist_ok=True)
t00 = time.time()
TX, RX, SEED = 10, 32, 2023
RNG = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
MODELS = ("B0", "B1", "B2", "B3")
CONDS = XD.DIR_ORDER + ["ALL"]


def log(msg):
    print(f"[exp81 {time.time() - t00:7.0f}s] {msg}", flush=True)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- model classes (verbatim from small_run23.py)
def rawspec(x):
    """arm T: B's spectral input, fftshift(fft(z)) / 16, re / im (B, 2, 256) float32"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    return torch.stack([Z.real, Z.imag], 1).float()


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

    def forward(self, x):
        t = self.in_norm(self.patch(rawspec(x)).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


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
        t = self.in_norm(self.patch(S).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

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


# ---------------------------------------------------------------- experiment 81
def tag(m, r):
    lo, hi = RNG[r]
    return {"B0": f"smallT_ManyRx_d64_noaug_r{r}_s2023", "B1": f"smallT_ManyRx_d64_noaug_lsca_r{r}_s2023",
            "B2": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_r{r}_s2023",
            "B3": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_lsca_r{r}_s2023"}[m]


def build(m, r):
    lo, hi = RNG[r]
    net = (TinyB(64, 4, 4, 256, 0.1, TX) if m == "B0" else TinyBL(64, 4, 4, 256, 0.1, TX, amp=True) if m == "B1"
           else TinyP(64, 4, 4, 256, 0.1, TX, None if m == "B2" else "amp", lo, hi, 9, SEED))
    ck = torch.load(os.path.join(a.w, "weights", tag(m, r) + ".pt"), map_location="cpu", weights_only=False)
    A = ck["args"]
    assert A["round"] == r and A["seed"] == SEED and A["arm"] == ("T" if m in ("B0", "B1") else "P"), (m, r, "weights")
    assert bool(A.get("lsc_amp", False)) == (m in ("B1", "B3")) and not A.get("lsc", False), (m, r, "M1a flag")
    if m in ("B2", "B3"):
        assert (A["phs_min"], A["phs_max"], A["phs_k"]) == (lo, hi, 9), (m, r, "M2 range")
    net.load_state_dict(ck["state"])
    return net.to(DEV).eval(), int(ck["epoch"])


def predict(net, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            _, o = net(torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).to(DEV))
            out.append(torch.softmax(o, 1).float().cpu().numpy())
    return np.concatenate(out)


def to_x(z):
    return np.stack([z.real, z.imag], 1).astype(np.float32)


log(f"device {DEV}; md5 exp81_measure {md5(__file__)[:8]} exp81_dirs {md5(XD.__file__)[:8]} exp80_modules2 {md5(E80.__file__)[:8]}")
U = {(r, d): load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
log("data loaded: " + ", ".join(f"{k}: {U[k][0].shape}" for k in [(0, 1), (31, 4)]))

# ---- parameters of every window of the 32 receivers, days 1-2 (fold independent)
links_path = os.path.join(OUT, "exp81_links.npz")
units12 = [(r, d) for r in range(RX) for d in (1, 2)]
Zall = np.concatenate([(U[u][0][:, 0].astype(np.float64) + 1j * U[u][0][:, 1].astype(np.float64)).astype(np.complex64) for u in units12])
rx_all = np.concatenate([np.full(len(U[u][1]), u[0]) for u in units12])
tx_all = np.concatenate([np.asarray(U[u][1]).astype(int) for u in units12])
th_all, kept_all, share_all, q_all = XD.estimate(Zall)
M_all, cnt_all, res_all = XD.pair_table(th_all, rx_all, tx_all, RX, TX)
kept_rx = {int(r): dict(kept=float(kept_all[rx_all == r].mean()), q10=float((kept_all & (q_all >= XD.QMIN))[rx_all == r].mean()))
           for r in range(RX)}
log(f"parameters estimated for {len(th_all)} windows; kept {kept_all.mean():.3f}; kept with q >= 10 dB "
    f"{(kept_all & (q_all >= XD.QMIN)).mean():.3f}; links with a mean {int(np.isfinite(M_all[..., 0]).sum())} / {RX * TX}, "
    f"with phase-type means {int(np.isfinite(M_all[..., XD.IX['Ph2']]).sum())}")
if not os.path.exists(links_path):
    np.savez_compressed(links_path, M=M_all, cnt=cnt_all, tau_resultant=res_all, pnames=np.array(XD.PNAMES))

folds = [0] if a.smoke else [0, 1, 2, 3]
for r in folds:
    jpath, npath = os.path.join(OUT, f"exp81_r{r}.json"), os.path.join(OUT, f"exp81_r{r}.npz")
    if os.path.exists(jpath):
        log(f"fold {r}: output exists, skipped")
        continue
    tf = time.time()
    rx_train, rx_test = main.split_receivers(RX, 4, r)
    info = dict(fold=r, rx_train=[int(v) for v in rx_train], rx_test=[int(v) for v in rx_test], kept_rx=kept_rx,
                md5=dict(measure=md5(__file__), dirs=md5(XD.__file__), modules=md5(E80.__file__)))
    # ---- windows: exactly small_run23.py's sets
    tr_units = [(q, d) for q in rx_train for d in (1, 2)]
    uid_all = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in tr_units])
    _, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=SEED)
    xt = np.concatenate([U[u][0] for u in tr_units])
    yt = np.concatenate([U[u][1] for u in tr_units])
    sets = {"seen_same": (xt[vidx], yt[vidx], uid_all[vidx])}
    for c, rxs, days in (("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
        us = [(q, d) for q in rxs for d in days]
        sets[c] = (np.concatenate([U[u][0] for u in us]), np.concatenate([U[u][1] for u in us]),
                   np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us]))
    del xt
    xs, ys, us_ = sets["seen_same"]
    if a.smoke:
        xs, ys, us_ = xs[:600], ys[:600], us_[:600]
    n = len(ys)
    rx_w, tx_w = (us_ // 10).astype(int), np.asarray(ys).astype(int)
    zs = xs[:, 0].astype(np.float64) + 1j * xs[:, 1].astype(np.float64)
    # ---- decomposition over the training receivers
    dec = XD.decompose(M_all, list(rx_train))
    info["decomposition"] = dec
    info["directions"] = XD.direction_summary(dec)
    log(f"fold {r}: train rx {list(rx_train)}; directions " + "; ".join(
        f"{k} g {v['gap']:.4g} d {v['device']:.4g} rho {v['rho']:.3f}" for k, v in info["directions"].items()))
    # ---- V2 on the training receivers' windows (days 1-2), scale-R draws
    tr_mask = np.isin(rx_all, rx_train)
    idx_v2 = np.nonzero(tr_mask & kept_all)[0]
    idx_v2 = idx_v2[np.random.RandomState(81000 + 100 * r + 77).choice(len(idx_v2), min(4000, len(idx_v2)), replace=False)]
    z_v2 = Zall[idx_v2].astype(np.complex128)
    d_v2, _ = XD.draws_R(rx_all[idx_v2], tx_all[idx_v2], M_all, list(rx_train), np.random.RandomState(81000 + 100 * r + 78))
    info["V2"] = {Dn: XD.check_v2(z_v2, th_all[idx_v2], d_v2, Dn) for Dn in ["A", "Ph", "T", "F", "Ps", "E"]}
    info["V2"]["N"] = XD.check_v2_noise(z_v2, th_all[idx_v2], np.random.RandomState(81000 + 100 * r + 79))
    del z_v2
    log(f"fold {r}: V2 " + json.dumps({k: ({p: (round(w['slope'], 3), round(w['corr'], 3)) for p, w in v.items()} if k != "N" else
                                           round(v["median_drop"], 3)) for k, v in info["V2"].items()}))
    # ---- models and V0
    nets, info["V0"], info["epochs"] = {}, {}, {}
    out = dict(y=np.asarray(ys).astype(np.int8), unit=np.asarray(us_).astype(np.int16))
    for m in MODELS:
        nets[m], info["epochs"][m] = build(m, r)
        Z = np.load(os.path.join(a.w, f"probs_{tag(m, r)}.npz"))
        names = list(Z["cond_names"])
        v0 = {}
        for c in ("seen_same", "CR", "CRD"):
            x_, y_, u_ = sets[c]
            if a.smoke:
                x_, y_, u_ = x_[:600], y_[:600], u_[:600]
            pr = predict(nets[m], x_)
            mm = np.nonzero(Z["cond"] == names.index(c))[0][:len(y_)]
            assert np.array_equal(Z["label"][mm].astype(int), np.asarray(y_).astype(int)), (m, r, c, "labels")
            assert np.array_equal(Z["unit"][mm].astype(int), np.asarray(u_).astype(int)), (m, r, c, "units")
            ps = Z["probs"][mm].astype(np.float32)
            v0[c] = dict(n=int(len(y_)), argmax_agree=float((pr.argmax(1) == ps.argmax(1)).mean()),
                         max_abs_diff=float(np.abs(pr - ps).max()), acc=float(100 * (pr.argmax(1) == np.asarray(y_)).mean()))
            if c == "seen_same":
                out[f"clean_{m}"] = pr.argmax(1).astype(np.int8)
        info["V0"][m] = v0
        log(f"fold {r}: {m} V0 " + "; ".join(f"{c} agree {v['argmax_agree']:.5f} maxdiff {v['max_abs_diff']:.2e} acc {v['acc']:.2f}"
                                             for c, v in v0.items()))
    # ---- draws and changed predictions
    info["applied"] = {}
    for sc in ("R", "W"):
        for k in ([0] if a.smoke else [0, 1]):
            if sc == "R":
                d, rp = XD.draws_R(rx_w, tx_w, M_all, list(rx_train), np.random.RandomState(81000 + 100 * r + k))
            else:
                d = XD.draws_W(rx_w, tx_w, th_all, rx_all, tx_all, np.random.RandomState(81000 + 100 * r + 50 + k))
            out[f"d_{sc}{k}"] = d.astype(np.float32)
            s_base = M_all[rx_w, tx_w, XD.IX["snr"]]
            for c in CONDS:
                which = XD.DIR_ORDER if c == "ALL" else [c]
                cols = [XD.IX[q] for Dn in which for q in XD.DIRS[Dn]]
                app = (np.isfinite(d[:, cols]).any(1) if c == "ALL" else np.isfinite(d[:, cols]).all(1))
                if c in ("N", "ALL"):
                    nz = np.isfinite(d[:, XD.IX["snr"]]) & (np.nan_to_num(d[:, XD.IX["snr"]]) < 0) & np.isfinite(s_base)
                    if c == "N":
                        app = nz
                    out[f"noise_{sc}{k}"] = nz
                rng = np.random.RandomState(81000 + 100 * r + 90 + 2 * k + (sc == "W"))
                zc = XD.apply_dirs(zs, d, which, snr_base=s_base, rng=rng)
                xc = to_x(zc)
                out[f"app_{sc}{k}_{c}"] = app
                info["applied"][f"{sc}{k}_{c}"] = float(app.mean())
                for m in MODELS:
                    out[f"pred_{m}_{sc}{k}_{c}"] = predict(nets[m], xc).argmax(1).astype(np.int8)
            log(f"fold {r}: scale {sc} draw {k} done; applied share " + " ".join(f"{c} {info['applied'][f'{sc}{k}_{c}']:.3f}" for c in CONDS)
                + "; acc drop B0 / B2: " + " ".join(
                    f"{c} {100 * ((out['clean_B0'] == out['y']).mean() - (out[f'pred_B0_{sc}{k}_{c}'] == out['y']).mean()):+.2f} / "
                    f"{100 * ((out['clean_B2'] == out['y']).mean() - (out[f'pred_B2_{sc}{k}_{c}'] == out['y']).mean()):+.2f}" for c in CONDS))
    info["seconds"] = time.time() - tf
    assert not os.path.exists(npath) and not os.path.exists(jpath), "output exists: not overwritten"
    np.savez_compressed(npath, **out)
    json.dump(info, open(jpath, "w"), indent=1)
    log(f"fold {r}: written {npath} ({time.time() - tf:.0f} s)")
    del nets
    if DEV == "cuda":
        torch.cuda.empty_cache()
log("EXP81_MEASURE_DONE")
