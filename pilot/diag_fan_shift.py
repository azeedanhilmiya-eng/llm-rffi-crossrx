"""Before plugging the blind LO alignment into the IB-RFF / FAN pipeline (2026-11-08), measure on THEIR protocol
(ManyRx, non-equalized, first 100 signals per tx, per-sample power normalization) with our reproduced stage-1 FAN
weights (seed 2023, alpha 0):
  1. LO offsets per (receiver, day) unit, blind, from unlabeled packets (lag-100 L-STF CFO + density alignment, as in
     common.py): how large is the spread across receivers, and how much does a receiver move between days?
  2. Tuning curve: accuracy of FAN when every test signal is shifted by -2..+2 kHz (unseen CR / CRD receivers, and the
     training receivers' 30% validation split = seen). If FAN ignores such shifts, alignment cannot help it.
  3. Test-time alignment only: test units shifted onto the training receivers' reference, no retraining.
Run from the IB-RFF training copy (cwd), so that backbones/ and utils/ import as in main.py.
usage: python diag_fan_shift.py OUT.json
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.getcwd())
from utils.load_data import load_single_dataset  # noqa: E402

FS = 25e6
STEP = 0.05
GRID = np.arange(-60, 60, STEP)


def to_c(x):
    return x[:, 0, :] + 1j * x[:, 1, :]


def to_r(z):
    return np.stack([z.real, z.imag], 1).astype(np.float32)


def cfo_coarse(z, P=20):
    s = z[:, :160]
    return np.angle((s[:, P:] * np.conj(s[:, :-P])).sum(1)) / (2 * np.pi * P) * FS / 1e3


def cfo_fine(z, P=100):
    c = cfo_coarse(z)
    ph = np.angle((z[:, P:200] * np.conj(z[:, :200 - P])).sum(1))
    k = np.round((2 * np.pi * P * c * 1e3 / FS - ph) / (2 * np.pi))
    return (ph + 2 * np.pi * k) / (2 * np.pi * P) * FS / 1e3


def density(f, bw=0.3):
    f = f[np.abs(f) < 60]
    h = np.histogram(f, bins=np.append(GRID, GRID[-1] + STEP))[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-60, 61) * STEP / bw) ** 2)
    return np.convolve(h, k / k.sum(), mode="same") / max(len(f), 1)


def align(f, ref, span=5.0):
    d, best = density(f), None
    for o in np.arange(-span, span + 1e-3, STEP):
        sc = float((np.roll(d, -int(round(o / STEP))) * ref).sum())
        best = (sc, o) if best is None or sc > best[0] else best
    return float(best[1])


def group(fl, iters=3):
    offs = np.zeros(len(fl))
    for _ in range(iters):
        ref = np.mean([density(f - o) for f, o in zip(fl, offs)], 0)
        offs = np.array([align(f, ref) for f in fl])
    return offs, np.mean([density(f - o) for f, o in zip(fl, offs)], 0)


def shift(x, khz):
    n = np.arange(x.shape[2])
    return to_r(to_c(x) * np.exp(2j * np.pi * khz * 1e3 * n / FS)[None])


@torch.no_grad()
def acc(model, x, y, bs=512):
    c = 0
    for i in range(0, len(x), bs):
        _, out = model(torch.from_numpy(x[i:i + bs]).cuda())
        c += (out.argmax(1).cpu().numpy() == y[i:i + bs]).sum()
    return float(c) / len(x)


TX, RX, ROUNDS = 10, 32, 4
U = {(r, d): load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
F = {k: cfo_fine(to_c(v[0].astype(np.float32))) for k, v in U.items()}
out = {"units": {}, "rounds": {}}

# 1. offsets of all 128 units aligned to one common reference (all units), for the spread statistics
keys = sorted(U)
offs_all, _ = group([F[k] for k in keys])
O = {k: float(o) for k, o in zip(keys, offs_all)}
out["units"] = {f"{r}_{d}": O[(r, d)] for r, d in keys}
M = np.array([[O[(r, d)] for d in (1, 2, 3, 4)] for r in range(RX)])
out["spread"] = dict(across_rx_sd=float(M.mean(1).std()), within_rx_day_sd=float(M.std(1).mean()),
                     day12_vs_34_mean_abs=float(np.abs(M[:, :2].mean(1) - M[:, 2:].mean(1)).mean()))
print("spread", out["spread"], flush=True)

SHIFTS = [-2, -1, -0.5, 0, 0.5, 1, 2]
for rd in range(ROUNDS):
    test = list(range(rd * 8, rd * 8 + 8))
    train = [r for r in range(RX) if r not in test]
    path = f"weights/FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={rd}_seed=2023.pth"
    model = torch.load(path, map_location="cuda").eval()
    xt = np.concatenate([U[(r, d)][0] for r in train for d in (1, 2)]).astype(np.float32)
    yt = np.concatenate([U[(r, d)][1] for r in train for d in (1, 2)])
    _, xv, _, yv = train_test_split(xt, yt, test_size=0.3, random_state=2023)   # main.py's validation split
    sets = {"seen_val": (xv, yv)}
    for name, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        sets[name] = (np.concatenate([U[(r, d)][0] for r in test for d in days]).astype(np.float32),
                      np.concatenate([U[(r, d)][1] for r in test for d in days]))
    res = {n: {str(s): acc(model, shift(x, s), y) for s in SHIFTS} for n, (x, y) in sets.items()}
    # 3. test-time alignment onto the reference of this round's training units (days 1-2)
    toffs, ref = group([F[(r, d)] for r in train for d in (1, 2)])
    for name, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        xs = [shift(U[(r, d)][0].astype(np.float32), -align(F[(r, d)], ref)) for r in test for d in days]
        res[name]["tta_align"] = acc(model, np.concatenate(xs), sets[name][1])
    res["train_off_sd"] = float(toffs.std())
    out["rounds"][rd] = res
    print(rd, json.dumps(res), flush=True)

for n in ("seen_val", "CR", "CRD"):
    out[f"mean_{n}"] = {str(s): float(np.mean([out["rounds"][rd][n][str(s)] for rd in range(ROUNDS)])) for s in SHIFTS}
for n in ("CR", "CRD"):
    out[f"mean_{n}"]["tta_align"] = float(np.mean([out["rounds"][rd][n]["tta_align"] for rd in range(ROUNDS)]))
print("MEAN", json.dumps({k: v for k, v in out.items() if k.startswith("mean")}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("DONE")
