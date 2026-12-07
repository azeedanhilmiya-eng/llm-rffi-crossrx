"""Experiment 52 (pre-registered in 千问实验记录.md, 2026-12-03 ~22:05; user "开始"): sensitivity of TA (experiment 50)
and T0 (experiment 48) to physical perturbations of the test windows. Inference only, no training.
Models: weights saved by small_run3.py / small_run4.py (arm T, d 64, 4 layers, 4 heads, FF 256); the definitions of
rawspec and TinyB are executed verbatim from small_run4.py (md5 84b25921).
Test sets: ManyRx fold --round, CR (test receivers, days 1-2) and CRD (days 3-4), built exactly as small_run4.py.
Perturbations on the complex IQ window z[n], n = 0..255, fs = 25 MHz (registered):
  fd  d in {0.25, 0.5, 1, 2, 4} samples: FFT, times exp(-j 2 pi k s d / 256) with signed k, IFFT (circular fractional
      shift; s = +-1 per window, RandomState(5100 + round));
  ph  phi in {45, 90, 180} degrees: z exp(j phi);
  cfo df in {2, 5, 10, 20} kHz: z exp(j 2 pi s df n / fs) (s = +-1 per window, RandomState(5300 + round));
  snr {20, 10, 5} dB: z + sqrt(P / 10^(snr/10) / 2) (a + j b), P = mean |z|^2 of the window, a, b standard normal from
      RandomState(5200 + round) (one noise draw per set, scaled per level).
Self-checks (stop if one fails): clean predictions vs the saved probs (argmax agreement >= 99.9 %, accuracy within 0.05 of
the json); zero perturbations are the identity (<= 1e-6); fd 1 equals a circular shift by one sample (<= 1e-5); fd, ph,
cfo keep the window power (relative difference <= 1e-6).
Output (never overwritten): <out>/diag52_r<round>.npz (predicted class per model, set and condition, int8) and .json.
usage (in R, PYTHONPATH=$R/baselines/_shims): python diag52.py --code IBRFF_DIR --out runs/exp52/ManyRx --round 0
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
p.add_argument("--round", type=int, required=True)
p.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_run4.py"))
p.add_argument("--eval_bs", type=int, default=1024)
a = p.parse_args()
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODELS = {"T0": ("exp48", "smallT_ManyRx_d64_noaug"), "TA": ("exp50", "smallT_ManyRx_d64_saug")}
os.makedirs(a.out, exist_ok=True)
OUT = os.path.join(a.out, f"diag52_r{a.round}")
assert not os.path.exists(OUT + ".npz") and not os.path.exists(OUT + ".json"), "output exists: not overwritten"
t0 = time.time()


def log(msg):
    print(f"[diag52 r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402,F401  (used by the executed definitions)
import torch.nn.functional as F  # noqa: E402,F401

DEV = "cuda"
src = open(a.src, encoding="utf-8").read()
tree = ast.parse(src)
defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("rawspec", "TinyB")]
assert [n.name for n in defs] == ["rawspec", "TinyB"], [n.name for n in defs]
exec(compile(ast.Module(defs, []), a.src, "exec"), globals())

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402

TX, RXN, FS, N = 10, 32, 25e6, 256
rx_train, rx_test = main.split_receivers(RXN, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
sets = {}
for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    us = [(r, d) for r in rx_test for d in days]
    U = [load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r, d in us]
    sets[c] = (np.concatenate([u[0] for u in U]).astype(np.float32), np.concatenate([u[1] for u in U]).astype(int),
               np.concatenate([np.full(len(u[1]), r * 10 + d) for u, (r, d) in zip(U, us)]))
log(f"test rx {rx_test}: CR {sets['CR'][0].shape}, CRD {sets['CRD'][0].shape}")

# ---------------------------------------------------------------- perturbations (numpy float64)
KS = np.fft.fftfreq(N) * N   # signed bin index
NN = np.arange(N)


def cplx(x):
    return x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)


def real(z):
    return np.stack([z.real, z.imag], 1).astype(np.float32)


def fd(z, d, s):
    return np.fft.ifft(np.fft.fft(z, axis=1) * np.exp(-2j * np.pi * KS[None, :] * (s * d)[:, None] / N), axis=1)


def ph(z, deg):
    return z * np.exp(1j * np.deg2rad(deg))


def cfo(z, khz, s):
    return z * np.exp(2j * np.pi * (s * khz * 1e3)[:, None] * NN[None, :] / FS)


def awgn(z, snr, w):
    pw = (np.abs(z) ** 2).mean(1, keepdims=True)
    return z + np.sqrt(pw / 10 ** (snr / 10) / 2) * w


CONDS = ["clean"] + [f"fd{d}" for d in (0.25, 0.5, 1, 2, 4)] + [f"ph{g}" for g in (45, 90, 180)] \
    + [f"cfo{k}" for k in (2, 5, 10, 20)] + [f"snr{s}" for s in (20, 10, 5)]
rs_fd, rs_cfo, rs_n = np.random.RandomState(5100 + a.round), np.random.RandomState(5300 + a.round), np.random.RandomState(5200 + a.round)
draw = {}
for c in ("CR", "CRD"):
    n = len(sets[c][1])
    draw[c] = dict(sfd=rs_fd.choice([-1.0, 1.0], n), scfo=rs_cfo.choice([-1.0, 1.0], n),
                   w=rs_n.randn(n, N) + 1j * rs_n.randn(n, N))


def make(c, cond):
    z = cplx(sets[c][0])
    if cond == "clean":
        return z
    if cond.startswith("fd"):
        return fd(z, float(cond[2:]), draw[c]["sfd"])
    if cond.startswith("ph"):
        return ph(z, float(cond[2:]))
    if cond.startswith("cfo"):
        return cfo(z, float(cond[3:]), draw[c]["scfo"])
    return awgn(z, float(cond[3:]), draw[c]["w"])


# self-checks of the perturbations
z = cplx(sets["CR"][0][:2000])
s1 = np.ones(len(z))
pw = (np.abs(z) ** 2).mean(1)
chk = dict(identity=max(float(np.abs(fd(z, 0.0, s1) - z).max()), float(np.abs(ph(z, 0.0) - z).max()),
                        float(np.abs(cfo(z, 0.0, s1) - z).max())),
           fd1_roll=float(np.abs(fd(z, 1.0, s1) - np.roll(z, 1, axis=1)).max()),
           power=max(float(np.abs((np.abs(v) ** 2).mean(1) / pw - 1).max()) for v in (fd(z, 0.5, s1), ph(z, 90.0), cfo(z, 10.0, s1))))
log(f"self-check perturbations (identity <= 1e-6, fd1 roll <= 1e-5, power <= 1e-6): {chk}")
assert chk["identity"] <= 1e-6 and chk["fd1_roll"] <= 1e-5 and chk["power"] <= 1e-6, "perturbation self-check failed: stop"


# ---------------------------------------------------------------- models
def predict(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            out.append(model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs])).to(DEV))[1].argmax(1).cpu().numpy())
    return np.concatenate(out).astype(np.int8)


res, preds = {"conds": CONDS, "selfcheck": dict(perturb=chk)}, {}
for name, (exp, tag) in MODELS.items():
    W = torch.load(os.path.join(R, "runs", exp, "ManyRx", "weights", f"{tag}_r{a.round}_s2023.pt"), map_location="cpu")
    wa = W["args"]
    assert (wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["arm"]) == (64, 4, 4, 256, "T"), wa
    model = TinyB(wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["dropout"], TX).to(DEV)
    model.load_state_dict(W["state"])
    model.eval()
    Z = np.load(os.path.join(R, "runs", exp, "ManyRx", f"probs_{tag}_r{a.round}_s2023.npz"))
    J = json.load(open(os.path.join(R, "runs", exp, "ManyRx", f"{tag}_r{a.round}_s2023.json")))
    for ci, c in ((2, "CR"), (3, "CRD")):
        x, y, uid = sets[c]
        m = Z["cond"] == ci
        assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), uid), (name, c)
        for cond in CONDS:
            pr = predict(model, x if cond == "clean" else real(make(c, cond)))
            preds[f"{name}|{c}|{cond}"] = pr
            res[f"{name}|{c}|{cond}"] = float(100 * (pr == y).mean())
        agree = float((preds[f"{name}|{c}|clean"] == Z["probs"][m].astype(np.float32).argmax(1)).mean())
        jacc = J["res"][f"r{a.round}_s2023"]["cond"][c]["overall"]["all"]
        res["selfcheck"][f"{name}|{c}"] = dict(agree=agree, acc=res[f"{name}|{c}|clean"], json=jacc)
        log(f"{name} {c}: clean {res[f'{name}|{c}|clean']:.2f} (json {jacc:.2f}, argmax agreement {100 * agree:.3f} %); "
            + " ".join(f"{k} {res[f'{name}|{c}|{k}']:.2f}" for k in CONDS[1:]))
        assert agree >= 0.999 and abs(res[f"{name}|{c}|clean"] - jacc) <= 0.05, f"clean self-check failed ({name} {c}): stop"
np.savez_compressed(OUT + ".npz", **{k.replace("|", "__"): v for k, v in preds.items()},
                    **{f"y__{c}": sets[c][1].astype(np.int8) for c in sets}, **{f"unit__{c}": sets[c][2].astype(np.int16) for c in sets})
json.dump(res, open(OUT + ".json", "w"), indent=1)
log("DONE")
