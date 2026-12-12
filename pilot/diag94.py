"""diag94.py (2026-12-08, experiment 94; user "查 M2 和频偏的关系"). Inference only, no training: is part of M2's gain on
WiSig a robustness to CFO? ManyRx fold --round, seed 2023, CR (test receivers, days 1-2) and CRD (days 3-4) built exactly
as small_run25 / diag52.
Models (existing weights, runs/exp80w/ManyRx/weights): B0 = smallT_ManyRx_d64_noaug_r{r}_s2023 (TinyB), B2 =
smallP_ManyRx_d64_noaug_osup_pk9sr{range}_r{r}_s2023 (TinyP, M2); definitions rawspec, TinyB, spec80, TinyP, K80, CAND80
executed verbatim from small_run25.py (md5 90f80274) with exp80_modules2 as E80.
1. Synthetic CFO: z exp(j 2 pi s df n / fs), df in {1, 2, 3, 5, 10} kHz, sign s = +-1 per window (RandomState(9400 + round),
   same draw for both models).
2. Natural CFO deviation of every test window: |w - mu_c| with w the v2 CFO (dmc2.cfo_and_crlb) of the original window and
   mu_c the median CFO of its true class over the training windows (training receivers x days 1-2 minus the validation
   split, as small_run25); saved for the local evaluation (exp94_eval.py), together with the per-window predictions.
Self-checks: clean predictions agree with the stored probs argmax >= 99.9 % and the clean accuracy equals the json (0.05);
the zero CFO perturbation is the identity; the CFO perturbation keeps the window power.
usage: python diag94.py --code IB-RFF --round r --out runs/exp94
"""
import argparse
import ast
import json
import math
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--round", type=int, required=True)
p.add_argument("--eval_bs", type=int, default=1024)
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, ".."))
SR = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
os.makedirs(a.out, exist_ok=True)
OUT = os.path.join(a.out, f"diag94_r{a.round}")
assert not os.path.exists(OUT + ".npz") and not os.path.exists(OUT + ".json"), "output exists: not overwritten"
t0 = time.time()


def log(msg):
    print(f"[diag94 r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, HERE)
import exp80_modules2 as E80  # noqa: E402
import dmc2  # noqa: E402

SRC = os.path.join(HERE, "small_run25.py")
WANT = {"rawspec", "TinyB", "spec80", "TinyP", "K80", "CAND80"}
NS = dict(torch=torch, nn=nn, F=F, np=np, math=math, E80=E80, __name__="sr25_defs")
got = []
for node in ast.parse(open(SRC, encoding="utf-8").read()).body:
    nm = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else (
        node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
    if nm in WANT:
        exec(compile(ast.Module(body=[node], type_ignores=[]), SRC, "exec"), NS)
        got.append(nm)
assert sorted(got) == sorted(WANT), got

sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

TX, RXN, FS, N = 10, 32, 25e6, 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"
rx_train, rx_test = main.split_receivers(RXN, 4, a.round)
# training-class CFO medians (training windows only)
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
Ut = [load_single_dataset("ManyRx", r, d, TX, "non_equalized")[:2] for r, d in tr_units]
uid_all = np.concatenate([np.full(len(u[1]), r * 10 + d) for u, (r, d) in zip(Ut, tr_units)])
_, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=2023)
tm = np.ones(len(uid_all), bool)
tm[vidx] = False
xt = np.concatenate([u[0] for u in Ut])
yt = np.concatenate([u[1] for u in Ut]).astype(int)
wt = dmc2.cfo_and_crlb(xt[:, 0].astype(np.float64) + 1j * xt[:, 1].astype(np.float64))[0]
MU = np.array([np.median(wt[tm & (yt == k)]) for k in range(TX)])
del Ut, xt
sets = {}
for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    us = [(r, d) for r in rx_test for d in days]
    U = [load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r, d in us]
    x = np.concatenate([u[0] for u in U]).astype(np.float32)
    y = np.concatenate([u[1] for u in U]).astype(int)
    w = dmc2.cfo_and_crlb(x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64))[0]
    sets[c] = (x, y, np.concatenate([np.full(len(u[1]), r * 10 + d) for u, (r, d) in zip(U, us)]), np.abs(w - MU[y]))
log(f"test rx {rx_test}: CR {sets['CR'][0].shape}, CRD {sets['CRD'][0].shape}; class CFO medians (kHz) {np.round(MU, 1).tolist()}")

NN = np.arange(N)
CONDS = ["clean"] + [f"cfo{k:g}" for k in (1, 2, 3, 5, 10)]
rs = np.random.RandomState(9400 + a.round)
SIGN = {c: rs.choice([-1.0, 1.0], len(sets[c][1])) for c in ("CR", "CRD")}


def make(c, cond):
    x = sets[c][0]
    if cond == "clean":
        return x
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    z = z * np.exp(2j * np.pi * (SIGN[c] * float(cond[3:]) * 1e3)[:, None] * NN[None, :] / FS)
    return np.stack([z.real, z.imag], 1).astype(np.float32)


z0 = sets["CR"][0][:500]
chk = dict(identity=0.0, power=0.0)
zc = z0[:, 0].astype(np.float64) + 1j * z0[:, 1].astype(np.float64)
z5 = zc * np.exp(2j * np.pi * 5e3 * NN[None, :] / FS)
chk["power"] = float(np.abs((np.abs(z5) ** 2).mean(1) / (np.abs(zc) ** 2).mean(1) - 1).max())
assert chk["power"] <= 1e-6, chk


def predict(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            out.append(model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs])).to(DEV))[1].argmax(1).cpu().numpy())
    return np.concatenate(out).astype(np.int8)


lo, hi = SR[a.round]
MODELS = {"B0": "smallT_ManyRx_d64_noaug", "B2": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}"}
res, preds = {"conds": CONDS, "selfcheck": dict(perturb=chk), "mu_khz": MU.tolist()}, {}
for name, tag in MODELS.items():
    base = os.path.join(R, "runs", "exp80w", "ManyRx")
    W = torch.load(os.path.join(base, "weights", f"{tag}_r{a.round}_s2023.pt"), map_location="cpu", weights_only=False)
    wa = W["args"]
    if name == "B0":
        model = NS["TinyB"](wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["dropout"], TX)
    else:
        assert (wa["phs_min"], wa["phs_max"], wa["phs_k"]) == (lo, hi, 9), wa
        model = NS["TinyP"](wa["d_model"], wa["layers"], wa["heads"], wa["ff"], wa["dropout"], TX, None, wa["phs_min"], wa["phs_max"], wa["phs_k"], wa["seed"])
    model.load_state_dict(W["state"])
    model = model.to(DEV).eval()
    Z = np.load(os.path.join(base, f"probs_{tag}_r{a.round}_s2023.npz"))
    J = json.load(open(os.path.join(base, f"{tag}_r{a.round}_s2023.json")))
    for ci, c in ((2, "CR"), (3, "CRD")):
        x, y, uid, dev = sets[c]
        m = Z["cond"] == ci
        assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), uid), (name, c)
        for cond in CONDS:
            pr = predict(model, make(c, cond))
            preds[f"{name}__{c}__{cond}"] = pr
            res[f"{name}|{c}|{cond}"] = float(100 * (pr == y).mean())
        agree = float((preds[f"{name}__{c}__clean"] == Z["probs"][m].astype(np.float32).argmax(1)).mean())
        jacc = list(J["res"].values())[0]["cond"][c]["overall"]["all"]
        res["selfcheck"][f"{name}|{c}"] = dict(agree=agree, acc=res[f"{name}|{c}|clean"], json=jacc)
        log(f"{name} {c}: clean {res[f'{name}|{c}|clean']:.2f} (json {jacc:.2f}, agree {100 * agree:.3f} %); "
            + " ".join(f"{k} {res[f'{name}|{c}|{k}']:.2f}" for k in CONDS[1:]))
        assert agree >= 0.999 and abs(res[f"{name}|{c}|clean"] - jacc) <= 0.05, f"clean self-check failed ({name} {c}): stop"
np.savez_compressed(OUT + ".npz", **preds, **{f"y__{c}": sets[c][1].astype(np.int8) for c in sets},
                    **{f"unit__{c}": sets[c][2].astype(np.int16) for c in sets}, **{f"dev__{c}": sets[c][3].astype(np.float32) for c in sets})
json.dump(res, open(OUT + ".json", "w"), indent=1)
log("DIAG94_DONE")
