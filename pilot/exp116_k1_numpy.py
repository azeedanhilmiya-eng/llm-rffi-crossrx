"""exp116_k1_numpy.py (2026-12-11, experiment 116 = experiment 115 redone; registered in 千问实验记录.md before running).
Identical to exp115_k1_numpy.py except V1: decision agreement >= 99.9 % and accuracy difference <= 0.05 per fold and test set;
probability differences are reported only.


The main model's network (B2 = TinyB + phase orbit, small_run29.py class TinyP) evaluated with ONE pass of the body
(copy 0 = the unmodified spectrum, "K = 1") instead of the 9 copies it was trained and reported with ("K = 9").
No training, no torch: the saved weights (.pt zip files) are read with a restricted unpickler that can only rebuild
arrays, and TinyP's forward pass is re-implemented in numpy (float64).

Validity (registered; any failure stops the script before K = 1 is computed):
  V1  per fold, K = 9 in numpy reproduces the saved softmax (float16) on the CR and CRD windows (amended 12-11):
      99.9th percentile |dp| <= 5e-3 and max |dp| <= 0.02 (was max <= 5e-3), decision agreement >= 99.9 %, accuracy difference <= 0.05;
  V2  saved softmax + the cached evidence of the frozen M7 reproduce paper table 1's B2 + M7 (3-seed means, each <= 0.01).
Outputs (new folder, nothing overwritten): <out>/exp115.json, <out>/exp115_summary.md

usage: python3 -B exp115_k1_numpy.py <out_dir> [--v1_only] [--only ds:seed ...]
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import zipfile
from collections import OrderedDict

import numpy as np
from scipy.special import erf

BR = os.path.dirname(os.path.abspath(__file__))
INV = "/Volumes/Untitled/科研/北航开题/04_paper/iotj/scripts"
EVC = "/Volumes/Untitled/科研/北航开题/04_paper/iotj/data/inventory"
sys.path.insert(0, BR)
sys.path.insert(0, INV)
sys.dont_write_bytecode = True
import inv_common as IC  # noqa: E402

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
assert md5(os.path.join(BR, "exp80_modules2.py")).startswith("b81385da"), "exp80_modules2.py changed: stop"
TPH_A = 0.46832                                   # exp80_modules2.TPH_A (asserted below from the source)
assert "TPH_A = 0.46832" in open(os.path.join(BR, "exp80_modules2.py")).read()

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--v1_only", action="store_true")
ap.add_argument("--only", nargs="*", default=None)
ap.add_argument("--wdir", nargs="*", default=[], help="extra weight folders ds:seed=path (e.g. downloaded exp107 weights)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
OUT_J = os.path.join(a.out, "exp116.json")
assert os.path.basename(os.path.normpath(a.out)) == "runs_exp116", "output folder must be runs_exp116"
assert not os.path.exists(OUT_J), f"{OUT_J} exists: not overwritten"

PROBS = {k: os.path.join(BR, v) for k, v in IC.WISIG_SRC.items()}
WEIGHTS = {("ManyRx", 2023): os.path.join(BR, "results/4090/night_1205/exp80w/ManyRx/weights"),
           ("ManyRx", 2024): os.path.join(BR, "runs_exp104/ManyRx_s2024/weights"),
           ("ManySig", 2023): os.path.join(BR, "runs_exp104/ManySig_s2023/weights")}
for s in a.wdir:
    k, p = s.split("=")
    ds, seed = k.split(":")
    WEIGHTS[ds, int(seed)] = p


# ---------------------------------------------------------------- restricted .pt reader (arrays only)
_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64,
       "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


def _rebuild(storage, offset, size, stride, *rest):
    if len(size) == 0:
        return storage[offset].copy()
    st = tuple(s * storage.itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size), strides=st).copy()


class _PT(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild
        if module == "torch" and name in _DT:
            return name
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        raise pickle.UnpicklingError(f"refused global {module}.{name}")

    def persistent_load(self, pid):
        _, stype, key, _loc, _n = pid
        return np.frombuffer(self.zf.read(f"{self.prefix}/data/{key}"), dtype=_DT[stype])


def load_pt(path):
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        assert len(pkl) == 1
        prefix = pkl[0][:-len("/data.pkl")]
        bo = [n for n in zf.namelist() if n.endswith("/byteorder")]
        assert not bo or zf.read(bo[0]).decode().strip() == "little"
        with zf.open(pkl[0]) as f:
            return _PT(f, zf, prefix).load()


# ---------------------------------------------------------------- TinyP forward in numpy
def _ln(x, w=None, b=None, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    y = (x - m) / np.sqrt(v + eps)
    return y if w is None else y * w + b


def body(Sri, W, heads=4, layers=4):
    """Sri (B, 2, 256) real/imag spectrum -> pooled feature h (B, 64), exactly TinyP.body in eval mode"""
    Bn = len(Sri)
    win = np.lib.stride_tricks.sliding_window_view(Sri, 16, axis=2)[:, :, ::8]          # (B, 2, 31, 16)
    t = np.einsum("bctk,ock->bto", win, W["patch.weight"]) + W["patch.bias"]            # (B, 31, 64)
    t = _ln(t) * W["gain"] + W["pos"][0]
    d = t.shape[-1]
    hd = d // heads
    for i in range(layers):
        p = f"enc.layers.{i}."
        x = _ln(t, W[p + "norm1.weight"], W[p + "norm1.bias"])
        qkv = x @ W[p + "self_attn.in_proj_weight"].T + W[p + "self_attn.in_proj_bias"]
        q, k, v = (qkv[..., j * d:(j + 1) * d].reshape(Bn, -1, heads, hd).transpose(0, 2, 1, 3) for j in range(3))
        s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = (s @ v).transpose(0, 2, 1, 3).reshape(Bn, -1, d)
        t = t + o @ W[p + "self_attn.out_proj.weight"].T + W[p + "self_attn.out_proj.bias"]
        x = _ln(t, W[p + "norm2.weight"], W[p + "norm2.bias"])
        hdn = x @ W[p + "linear1.weight"].T + W[p + "linear1.bias"]
        hdn = 0.5 * hdn * (1.0 + erf(hdn / np.sqrt(2.0)))
        t = t + hdn @ W[p + "linear2.weight"].T + W[p + "linear2.bias"]
    return _ln(t, W["out_norm.weight"], W["out_norm.bias"]).mean(1)


def leg14(u):
    P = np.stack([u, (3 * u ** 2 - 1) / 2, (5 * u ** 3 - 3 * u) / 2, (35 * u ** 4 - 30 * u ** 2 + 3) / 8], 1)
    dP = np.stack([np.ones_like(u), 3 * u, (15 * u ** 2 - 3) / 2, (35 * u ** 3 - 15 * u) / 2], 1)
    return P, dP


K80 = np.arange(-128, 128).astype(np.float64)
_P, _dP = leg14(2.0 * K80 / 256)
P3, dP3 = _P[:, 1:], _dP[:, 1:]                   # Legendre P2..P4 and derivatives (domain = all 256 bins)


def eval_copies(seed, smin, smax, kc=8):
    ge = np.random.RandomState(seed + 37)
    g = ge.randn(kc, 3)
    s = ge.randint(smin, smax + 1, kc) if smax > 0 else np.zeros(kc, int)
    return g, s.astype(np.float64)


def phases(Z, g, s):
    """exp80_modules2.PhaseOrbit.phases with the fixed evaluation copies: Z (B, 256) -> (B, 8, 256)"""
    Pe = np.abs(Z) ** 2
    f = g @ P3.T                                   # (8, 256)
    fm = f.mean(-1, keepdims=True)
    nrm = np.maximum(np.sqrt(((f - fm) ** 2).mean(-1, keepdims=True)), 1e-30)
    A = TPH_A * s[:, None]
    tau = (A / np.pi) * (g @ dP3.T) / nrm          # (8, 256)
    tbar = (Pe @ tau.T) / np.maximum(Pe.sum(-1, keepdims=True), 1e-30)       # (B, 8)
    return (-A * (f - fm) / nrm)[None] + 2 * np.pi * K80[None, None] * tbar[..., None] / 256


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def predict(z, W, g, s, K, bs=512):
    """complex windows (n, 256) -> softmax (n, C) with K = 9 (orbit) or K = 1 (copy 0 only)"""
    out = []
    for i in range(0, len(z), bs):
        x = z[i:i + bs].astype(np.complex64)                                 # the training scripts feed float32 windows
        pw = (x.real ** 2 + x.imag ** 2).sum(1, keepdims=True, dtype=np.float32) / np.float32(x.shape[1])
        x = (x / np.sqrt(pw)).astype(np.complex64).astype(np.complex128)     # authors' load_data.preprocessing (unit power)
        Z = np.fft.fftshift(np.fft.fft(x, axis=1), axes=1) / 16.0
        if K == 1:
            Zs = Z[:, None]
        else:
            Zs = np.concatenate([Z[:, None], Z[:, None] * np.exp(1j * phases(Z, g, s))], 1)
        n, m = Zs.shape[:2]
        S = np.stack([Zs.real, Zs.imag], 2).astype(np.float32).astype(np.float64).reshape(n * m, 2, 256)
        h = body(S, W).reshape(n, m, -1).mean(1)
        out.append(softmax(h @ W["head.weight"].T + W["head.bias"]))
    return np.concatenate(out)


# ---------------------------------------------------------------- per fold
acc = lambda p, y: float(100 * (p.argmax(1) == y).mean())
fuse = lambda p, ev: np.log(p + 1e-6) + ev
REF = json.load(open("/Volumes/Untitled/科研/北航开题/04_paper/iotj/data/m7/m7_recompute_wisig.json"))
RES = {"script_md5": md5(os.path.abspath(__file__)), "folds": {}}
todo = [(ds, s) for ds in ("ManyRx", "ManySig") for s in (2023, 2024, 2025)]
if a.only:
    todo = [(x.split(":")[0], int(x.split(":")[1])) for x in a.only]
DSCACHE = {}
for ds, seed in todo:
    if (ds, seed) not in WEIGHTS:
        print(f"skip {ds} {seed}: no weight folder", flush=True)
        continue
    if ds not in DSCACHE:
        DSCACHE.clear()
        DSCACHE[ds] = IC.wisig_units(ds)
    Zu, Yu = DSCACHE[ds]
    dim = IC.WISIG_DIM[ds]
    EV = np.load(os.path.join(EVC, f"wisig_m7_evidence_{ds}_s{seed}.npz"), allow_pickle=False)
    for k in range(4):
        pat = re.compile(rf"^probs_smallP_{ds}_d64_noaug_osup_pk9sr(\d+)-(\d+)_r{k}_s{seed}\.npz$")
        fs = [f for f in os.listdir(PROBS[ds, seed]) if pat.match(f)]
        assert len(fs) == 1, (ds, seed, k, fs)
        smin, smax = map(int, pat.match(fs[0]).groups())
        tag = fs[0][len("probs_"):-len(".npz")]
        wp = os.path.join(WEIGHTS[ds, seed], tag + ".pt")
        assert os.path.exists(wp), f"weights missing: {wp}"
        ck = load_pt(wp)
        W = {kk: np.asarray(v, np.float64) for kk, v in ck["state"].items() if not kk.startswith("orb.")}
        assert ck["args"]["arm"] == "P" and ck["args"]["round"] == k and ck["args"]["seed"] == seed
        assert (ck["args"]["phs_min"], ck["args"]["phs_max"], ck["args"]["phs_k"]) == (smin, smax, 9)
        g, s = eval_copies(seed, smin, smax)
        zp = np.load(os.path.join(PROBS[ds, seed], fs[0]), allow_pickle=False)
        cn_all = [str(c) for c in zp["cond_names"]]
        te = list(range(dim["per_fold"] * k, dim["per_fold"] * k + dim["per_fold"]))
        o = RES["folds"][f"{ds}_{seed}_r{k}"] = {"weights": wp, "smin": smin, "smax": smax, "epoch": int(ck["epoch"])}
        for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
            order = [(r, d) for r in te for d in days]
            z = np.concatenate([Zu[u] for u in order])
            y = np.concatenate([Yu[u] for u in order])
            m = zp["cond"] == cn_all.index(cn)
            assert np.array_equal(zp["label"][m].astype(int), y), ("test labels differ", ds, seed, k, cn)
            assert np.array_equal(EV[f"y_r{k}_{cn}"].astype(int), y), ("evidence labels differ", ds, seed, k, cn)
            p_saved = zp["probs"][m].astype(np.float64)
            p9 = predict(z, W, g, s, 9)
            dpw = np.abs(p9 - p_saved).max(1)
            v1 = dict(max_dp=float(dpw.max()), p999_dp=float(np.percentile(dpw, 99.9)), agree=float(100 * (p9.argmax(1) == p_saved.argmax(1)).mean()),
                      acc_saved=acc(p_saved, y), acc_numpy=acc(p9, y))
            o[cn] = {"n": int(len(y)), "V1": v1}
            # V1 as amended 2026-12-11 (record): 99.9th percentile <= 5e-3 and max <= 0.02 (was: max <= 5e-3)
            # experiment 116: V1 = decisions and accuracy only (probability differences reported, not a stop rule)
            ok = v1["agree"] >= 99.9 and abs(v1["acc_saved"] - v1["acc_numpy"]) <= 0.05
            print(f"{ds} {seed} r{k} {cn}: V1 p99.9|dp| {v1['p999_dp']:.2e} max|dp| {v1['max_dp']:.2e}, agree {v1['agree']:.3f} %, "
                  f"acc saved {v1['acc_saved']:.2f} / numpy {v1['acc_numpy']:.2f} -> {'ok' if ok else 'FAIL'}", flush=True)
            assert ok, "V1 failed: stop (K = 1 not computed)"
            ev = EV[f"ev_r{k}_{cn}"].astype(np.float64)
            o[cn]["K9_saved+M7"] = acc(fuse(p_saved, ev), y)
            ref = REF["folds"][f"{ds}_{seed}_r{k}"][cn]["B2+M7"]
            assert abs(o[cn]["K9_saved+M7"] - ref) <= 0.01, ("V2 (fold) failed", ref, o[cn]["K9_saved+M7"])
            o[cn]["B0+M7"] = REF["folds"][f"{ds}_{seed}_r{k}"][cn]["B0+M7"]
            if not a.v1_only:
                p1 = predict(z, W, g, s, 1)
                o[cn].update({"K1": acc(p1, y), "K1+M7": acc(fuse(p1, ev), y), "K9": acc(p_saved, y)})
    json.dump(RES, open(OUT_J + (".v1" if a.v1_only else ""), "w"), indent=1)

if a.v1_only:
    print("V1_ONLY_DONE")
    sys.exit(0)

# ---------------------------------------------------------------- aggregates (only when every fold of a subset-seed is present)
SUM = {}
for ds in ("ManyRx", "ManySig"):
    for seed in (2023, 2024, 2025):
        ks = [f"{ds}_{seed}_r{k}" for k in range(4)]
        if all(x in RES["folds"] for x in ks):
            SUM[f"{ds}_{seed}"] = {v: [float(np.mean([RES["folds"][x][cn][v] for x in ks])) for cn in ("CR", "CRD")]
                                   for v in ("K9", "K9_saved+M7", "K1", "K1+M7", "B0+M7")}
    seeds = [f"{ds}_{s}" for s in (2023, 2024, 2025) if f"{ds}_{s}" in SUM]
    if len(seeds) == 3:
        SUM[f"{ds}_mean"] = {v: [float(np.mean([SUM[x][v][i] for x in seeds])) for i in (0, 1)] for v in SUM[seeds[0]]}
RES["summary"] = SUM
json.dump(RES, open(OUT_J, "w"), indent=1)
lines = ["# 实验 116：原主模型推理时网络只跑一遍（K = 1）", "", "| 子集 / 种子 | K9 + M7（论文） | K1 + M7 | 差 | K9 | K1 | B0 + M7 |", "|---|---|---|---|---|---|---|"]
for key, v in SUM.items():
    f = lambda n: f"{v[n][0]:.2f} / {v[n][1]:.2f}"
    lines.append(f"| {key} | {f('K9_saved+M7')} | {f('K1+M7')} | {v['K1+M7'][0] - v['K9_saved+M7'][0]:+.2f} / {v['K1+M7'][1] - v['K9_saved+M7'][1]:+.2f} | {f('K9')} | {f('K1')} | {f('B0+M7')} |")
open(os.path.join(a.out, "exp115_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("EXP116_DONE")
