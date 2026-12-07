"""2x2 decomposition of the alignment gain on FAN (stage 1), the authors' ManyRx non-equalized protocol (2026-11-08):
model trained without / with alignment (align_runs/none, align_runs/align) x test receivers unshifted / aligned onto
the training reference. Only evaluation; no training. Off-diagonal cells: "test-time alignment only" (none model,
aligned test) and "training alignment only" (align model, unshifted test). The diagonal cells must reproduce the
chain logs (sanity check). Offset estimation = align_run.py (functions copied, align_run.py runs main at import).
Run from the IB-RFF code directory (backbones/ and utils/ import as in main.py).
Also stores per-transmitter accuracy of every cell (round-3 CRD loss vs the transmitters whose CFO moves across days).
usage: python eval_align_decomp.py WORK_ROOT OUT.json SEED [SEED ...]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from utils.load_data import load_single_dataset  # noqa: E402

FS, STEP = 25e6, 0.05
GRID = np.arange(-60, 60, STEP)


def to_c(x):
    return x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :]


def cfo_fine(z, P=100):
    s = z[:, :160]
    c = np.angle((s[:, 20:] * np.conj(s[:, :-20])).sum(1)) / (2 * np.pi * 20) * FS / 1e3
    ph = np.angle((z[:, P:200] * np.conj(z[:, :200 - P])).sum(1))
    k = np.round((2 * np.pi * P * c * 1e3 / FS - ph) / (2 * np.pi))
    return (ph + 2 * np.pi * k) / (2 * np.pi * P) * FS / 1e3


def density(f, bw=0.3):
    f = f[np.abs(f) < 60]
    h = np.histogram(f, bins=np.append(GRID, GRID[-1] + STEP))[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-60, 61) * STEP / bw) ** 2)
    return np.convolve(h, k / k.sum(), mode="same") / max(len(f), 1)


def align_to(f, ref, span=5.0):
    d, best = density(f), None
    for o in np.arange(-span, span + 1e-3, STEP):
        sc = float((np.roll(d, -int(round(o / STEP))) * ref).sum())
        best = (sc, o) if best is None or sc > best[0] else best
    return float(best[1])


def group(fl, iters=3):
    offs = np.zeros(len(fl))
    for _ in range(iters):
        ref = np.mean([density(f - o) for f, o in zip(fl, offs)], 0)
        offs = np.array([align_to(f, ref) for f in fl])
    return offs, np.mean([density(f - o) for f, o in zip(fl, offs)], 0)


def shift(x, khz):
    n = np.arange(x.shape[2])
    z = to_c(x) * np.exp(2j * np.pi * khz * 1e3 * n / FS)[None]
    return np.stack([z.real, z.imag], 1).astype(np.float32)


@torch.no_grad()
def predict(model, x, bs=512):
    return np.concatenate([model(torch.from_numpy(x[i:i + bs]).cuda())[1].argmax(1).cpu().numpy() for i in range(0, len(x), bs)])


def cell(model, x, y):   # overall accuracy and per-transmitter accuracy (%)
    ok = predict(model, x) == y
    return float(100 * ok.mean()), [float(100 * ok[y == t].mean()) if (y == t).any() else None for t in range(10)]


work, out_path, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
U = {(r, d): load_single_dataset("ManyRx", r, d, 10, "non_equalized") for r in range(32) for d in (1, 2, 3, 4)}
F = {k: cfo_fine(to_c(v[0])) for k, v in U.items()}
res = {}
for rd in range(4):
    test = list(range(rd * 8, rd * 8 + 8))
    train = [r for r in range(32) if r not in test]
    _, ref = group([F[(r, d)] for r in train for d in (1, 2)])
    toff = {(r, d): align_to(F[(r, d)], ref) for r in test for d in (1, 2, 3, 4)}
    sets = {}
    for exp, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        units = [(r, d) for r in test for d in days]
        y = np.concatenate([U[u][1] for u in units])
        sets[exp] = (np.concatenate([U[u][0] for u in units]).astype(np.float32),
                     np.concatenate([shift(U[u][0], -toff[u]) for u in units]), y)
    for seed in seeds:
        for arm in ("none", "align"):
            path = os.path.join(work, arm, "weights", f"FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={rd}_seed={seed}.pth")
            model = torch.load(path, map_location="cuda", weights_only=False).eval()
            for exp, (xr, xa, y) in sets.items():
                (ar, tr), (aa, ta) = cell(model, xr, y), cell(model, xa, y)
                res[f"{arm}_s{seed}_r{rd}_{exp}"] = dict(raw=ar, aligned=aa, raw_per_tx=tr, aligned_per_tx=ta)
            print(rd, seed, arm, {k: (round(v["raw"], 2), round(v["aligned"], 2)) for k, v in res.items()
                                  if k.startswith(f"{arm}_s{seed}_r{rd}_")}, flush=True)

summary = {}
for exp in ("CR", "CRD"):
    for arm in ("none", "align"):
        for test in ("raw", "aligned"):
            vals = [res[f"{arm}_s{s}_r{r}_{exp}"][test] for s in seeds for r in range(4)]
            summary[f"{exp}_{arm}model_{test}test"] = float(np.mean(vals))
print("SUMMARY", json.dumps(summary, indent=1), flush=True)
json.dump(dict(cells=res, summary=summary, seeds=seeds), open(out_path, "w"), indent=1)
print("DONE")
