"""Experiment 55, part A (pre-registered in 千问实验记录.md, 2026-12-03 ~23:28; user "写登记", "开始写代码"): causal test
of the sub-band explanation of TA's errors on the B210 receivers. Inference only, no training.
Model: TA (experiment 50's weights) of fold --round (registered: 1, test receivers 8-15); rawspec and TinyB are
executed verbatim from small_run4.py (md5 84b25921). Test sets CR / CRD built exactly as small_run4.py.
Conventions (registered): bins in fftshift order 0..255, frequency (bin - 128) x 97.66 kHz; noise floor of a window =
mean power of its far out-of-band bins (|k| >= 102: bins 0-26 and 230-255); "suppress bins lo..hi by A dB" = multiply
them by 10^(-A/20) and add complex Gaussian noise of the floor power (A = None: the bins become floor noise), then
renormalise the window to unit mean power.
Conditions: clean; kill7 (bins 48-63, the -7 MHz sub-band); att8, att16 (the same bins, 8 / 16 dB); kill54 (bins 64-95,
the -5.5 and -3.9 MHz sub-bands); kill754 (bins 48-95); kill3254 (bins 32-95; added 2026-12-03 before any run, report
only: the narrowband emission found near bin 57 leaks into the neighbouring bins). Noise from RandomState(5500 + round),
one draw per set.
Self-checks (stop if one fails): clean predictions vs the saved probs (argmax agreement >= 99.9 %, accuracy within 0.05
of the json); 0 dB without noise is the identity (<= 1e-6); after a kill the band's mean power is within 1 dB of the
floor (median over windows); unit mean power (<= 1e-6, float64).
Output (never overwritten): <out>/diag55_r<round>.npz (predicted class per set and condition, int8) and .json.
usage (in R, PYTHONPATH=$R/baselines/_shims): python diag55.py --code IBRFF_DIR --out runs/exp55/A --round 1
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--round", type=int, default=1)
p.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_run4.py"))
p.add_argument("--eval_bs", type=int, default=1024)
a = p.parse_args()
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXP, TAGM = "exp50", "smallT_ManyRx_d64_saug"
os.makedirs(a.out, exist_ok=True)
OUT = os.path.join(a.out, f"diag55_r{a.round}")
assert not os.path.exists(OUT + ".npz") and not os.path.exists(OUT + ".json"), "output exists: not overwritten"
t0 = time.time()


def log(msg):
    print(f"[diag55 r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402,F401  (used by the executed definitions)
import torch.nn.functional as F  # noqa: E402,F401

DEV = "cuda"
src = open(a.src, encoding="utf-8").read()
defs = [n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("rawspec", "TinyB")]
assert [n.name for n in defs] == ["rawspec", "TinyB"], [n.name for n in defs]
exec(compile(ast.Module(defs, []), a.src, "exec"), globals())

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402

TX, RXN = 10, 32
rx_train, rx_test = main.split_receivers(RXN, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
sets = {}
for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    us = [(r, d) for r in rx_test for d in days]
    U = [load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r, d in us]
    sets[c] = (np.concatenate([u[0] for u in U]).astype(np.float32), np.concatenate([u[1] for u in U]).astype(int),
               np.concatenate([np.full(len(u[1]), r * 10 + d) for u, (r, d) in zip(U, us)]))
log(f"test rx {rx_test}: CR {sets['CR'][0].shape}, CRD {sets['CRD'][0].shape}")

# ---------------------------------------------------------------- the registered intervention (numpy float64)
FAR = np.r_[0:27, 230:256]
CONDS = {"kill7": (48, 63, None), "att8": (48, 63, 8.0), "att16": (48, 63, 16.0), "kill54": (64, 95, None), "kill754": (48, 95, None),
         "kill3254": (32, 95, None)}


def cplx(x):
    return x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)


def real(z):
    return np.stack([z.real, z.imag], 1).astype(np.float32)


def suppress(z, lo, hi, att_db, w):
    """z (N, 256) complex; bins lo..hi (fftshift order, inclusive) times 10^(-att_db/20) (None: 0) plus the noise
    w (N, 256; re, im standard normal) scaled to the window's floor power; unit mean power"""
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    floor = (np.abs(Z[:, FAR]) ** 2).mean(1, keepdims=True)
    g = 0.0 if att_db is None else 10 ** (-att_db / 20)
    Z[:, lo:hi + 1] = Z[:, lo:hi + 1] * g + np.sqrt(floor / 2) * w[:, lo:hi + 1]
    y = np.fft.ifft(np.fft.ifftshift(Z, axes=1), axis=1)
    return y / np.sqrt((np.abs(y) ** 2).mean(1, keepdims=True))


rs = np.random.RandomState(5500 + a.round)
W = {c: rs.randn(len(sets[c][1]), 256) + 1j * rs.randn(len(sets[c][1]), 256) for c in ("CR", "CRD")}

z = cplx(sets["CR"][0][:2000])
k7 = suppress(z, 48, 63, None, W["CR"][:2000])
Pk = np.abs(np.fft.fftshift(np.fft.fft(k7, axis=1), axes=1)) ** 2
chk = dict(identity=float(np.abs(suppress(z, 48, 63, 0.0, np.zeros_like(z)) - z).max()),
           kill_level_db=float(np.median(10 * np.log10(Pk[:, 48:64].mean(1) / Pk[:, FAR].mean(1)))),
           power=float(np.abs((np.abs(k7) ** 2).mean(1) - 1).max()))
log(f"self-check intervention (identity <= 1e-6, |kill level| <= 1 dB, power <= 1e-6): {chk}")
assert chk["identity"] <= 1e-6 and abs(chk["kill_level_db"]) <= 1.0 and chk["power"] <= 1e-6, "intervention self-check failed: stop"


# ---------------------------------------------------------------- model
def predict(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            out.append(model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs])).to(DEV))[1].argmax(1).cpu().numpy())
    return np.concatenate(out).astype(np.int8)


Wt = torch.load(os.path.join(R, "runs", EXP, "ManyRx", "weights", f"{TAGM}_r{a.round}_s2023.pt"), map_location="cpu")
wa = Wt["args"]
assert (wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["arm"]) == (64, 4, 4, 256, "T"), wa
model = TinyB(wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["dropout"], TX).to(DEV)
model.load_state_dict(Wt["state"])
model.eval()
Zs = np.load(os.path.join(R, "runs", EXP, "ManyRx", f"probs_{TAGM}_r{a.round}_s2023.npz"))
J = json.load(open(os.path.join(R, "runs", EXP, "ManyRx", f"{TAGM}_r{a.round}_s2023.json")))
res, preds = {"conds": ["clean"] + list(CONDS), "selfcheck": dict(intervention=chk)}, {}
for ci, c in ((2, "CR"), (3, "CRD")):
    x, y, uid = sets[c]
    m = Zs["cond"] == ci
    assert np.array_equal(Zs["label"][m].astype(int), y) and np.array_equal(Zs["unit"][m].astype(int), uid), c
    preds[f"TA__{c}__clean"] = predict(model, x)
    for name, (lo, hi, att) in CONDS.items():
        preds[f"TA__{c}__{name}"] = predict(model, real(suppress(cplx(x), lo, hi, att, W[c])))
    for name in res["conds"]:
        res[f"TA|{c}|{name}"] = float(100 * (preds[f"TA__{c}__{name}"] == y).mean())
    agree = float((preds[f"TA__{c}__clean"] == Zs["probs"][m].astype(np.float32).argmax(1)).mean())
    jacc = J["res"][f"r{a.round}_s2023"]["cond"][c]["overall"]["all"]
    res["selfcheck"][c] = dict(agree=agree, acc=res[f"TA|{c}|clean"], json=jacc)
    rx = uid // 10
    log(f"{c}: clean {res[f'TA|{c}|clean']:.2f} (json {jacc:.2f}, argmax agreement {100 * agree:.3f} %); all windows: "
        + " ".join(f"{k} {res[f'TA|{c}|{k}']:.2f}" for k in CONDS))
    for grp, ids in (("rx 8/10/11", (8, 10, 11)), ("rx 12/14", (12, 14)), ("rx 15", (15,)), ("rx 9/13 (N210)", (9, 13))):
        g = np.isin(rx, ids)
        log(f"   {grp} (all windows): " + " ".join(f"{k} {100 * (preds[f'TA__{c}__{k}'][g] == y[g]).mean():.2f}" for k in res["conds"]))
    assert agree >= 0.999 and abs(res[f"TA|{c}|clean"] - jacc) <= 0.05, f"clean self-check failed ({c}): stop"
np.savez_compressed(OUT + ".npz", **preds, **{f"y__{c}": sets[c][1].astype(np.int8) for c in sets},
                    **{f"unit__{c}": sets[c][2].astype(np.int16) for c in sets})
json.dump(res, open(OUT + ".json", "w"), indent=1)
log("DONE")
