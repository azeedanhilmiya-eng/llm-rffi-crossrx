"""exp110_m7.py (2026-12-10, experiment 110, registered in 千问实验记录.md before computing; user "做成模块").
Applies the module M7 (m7_inv.py, frozen) to the finished runs, from their saved per-window predictions and the raw data;
no network is trained. Part A: official numbers. Part B: ablations (reported only; the module does not change).
WiSig: M7 is fitted on the network's own training split, reproduced from the authors' train_test_split(test_size = 0.3,
random_state = seed): RandomState(seed).permutation(n), the first ceil(0.3 n) indices are the validation windows; the
reproduction is asserted against the run's saved "seen_same" labels and units. WiFi_RFFI: the authors' split, as the runs.
usage: python3 -E exp110_m7.py <ManySig.pkl> <ManyRx.pkl.zip> <wifi npz dir> <out.json>   (run from pilot/baselines_run)
"""
import glob
import json
import os
import pickle
import random
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m7_inv as M7  # noqa: E402
import resync_eval as RSE  # noqa: E402

ms_pkl, mr_zip, npz_dir, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
VARS = {"M7": dict(groups=("mag", "lev", "ph2")), "mag": dict(groups=("mag", "lev")), "ph2": dict(groups=("ph2",)),
        "mag_ph1": dict(groups=("mag", "lev", "ph1")), "joint": dict(groups=("mag", "lev", "ph2"), joint=True)}
RES = {"wifi": {}, "wisig": {}, "checks": {}}
acc = lambda s, y: float(100 * (s.argmax(1) == y).mean())


# ---------------------------------------------------------------- WiFi_RFFI
def perm(n, seed):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


def wifi_cells(path, devs):
    Zf = np.load(path)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    C, R = {}, {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            z = X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64)
            C[r, ci], R[r, ci] = M7.band_features(z), M7.band_features(z, derot=False)
    return C, R


def part(C, r, nd, s, train):
    F = []
    for ci in range(nd):
        n = len(C[r, ci])
        p = perm(n, s)
        F.append(C[r, ci][p[:round(n * 0.6)] if train else p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]])
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def wifi_eval(name, tr, te, nd, probs_pat, key, same, second_pat=None):
    (Ctr, Rtr), (Cte, Rte) = tr, te
    cells = {}
    for s in range(5):
        for r in range(1, 6):
            Ftr, ytr = part(Ctr, r, nd, s, True)
            models = {v: M7.fit(Ftr, ytr, nd, **kw) for v, kw in VARS.items()}
            mraw = M7.fit(part(Rtr, r, nd, s, True)[0], ytr, nd)
            B = np.load(probs_pat.format(r=r, s=s))
            A2 = np.load(second_pat.format(r=r, s=s)) if second_pat else None
            for t in range(1, 6):
                if same and t == r:
                    continue
                F, y = part(Cte, t, nd, s, False)
                assert np.array_equal(B[f"y_{key}{t}"].astype(int), y), ("labels differ", name, r, s, t)
                p = B[f"{key}{t}"].astype(np.float64)
                o = cells.setdefault(f"{r}{t}", {})
                o.setdefault("net", []).append(acc(p, y))
                for v, m in models.items():
                    ev = M7.evidence(F, m)
                    o.setdefault(f"net+{v}", []).append(acc(M7.fuse(p, ev), y))
                    if v == "M7":
                        o.setdefault("M7_alone", []).append(acc(ev, y))
                o.setdefault("net+raw", []).append(acc(M7.fuse(p, M7.evidence(part(Rte, t, nd, s, False)[0], mraw)), y))
                if A2 is not None:
                    o.setdefault("net+second", []).append(acc(np.log(p + 1e-6) + np.log(A2[f"{key}{t}"].astype(np.float64) + 1e-6), y))
    RES["wifi"][name] = {c: {k: float(np.mean(v)) for k, v in o.items()} for c, o in cells.items()}
    print("wifi", name, "done", flush=True)


W = wifi_cells(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), [4, 5, 6, 7, 8, 10, 11, 12, 13, 14])
wifi_eval("wired", W, W, 10, "runs_exp102/exp102w/probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz", "rx", True,
          "runs_exp88/runs/exp88/probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz")
del W
D8, D10 = [1, 6, 7, 8, 9, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
WC = wifi_cells(os.path.join(npz_dir, "wifirffi_20251109_w256_first500.npz"), D8)
WO8 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D8)
PC = "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"
wifi_eval("corridor", WC, WC, 8, PC, "rx", True)
wifi_eval("corridor_to_office", WC, WO8, 8, PC, "x_rx", False)
del WC, WO8
WO = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D10)
wifi_eval("office", WO, WO, 10, "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz", "rx", True)
del WO

# ---------------------------------------------------------------- WiSig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
SRC = {("ManySig", 2023): "runs_exp104/ManySig_s2023", ("ManySig", 2024): "runs_exp107/ManySig_s2024", ("ManySig", 2025): "runs_exp107/ManySig_s2025",
       ("ManyRx", 2023): "runs_exp102/snap1/ManyRx", ("ManyRx", 2024): "runs_exp104/ManyRx_s2024", ("ManyRx", 2025): "runs_exp107/ManyRx_s2025"}


def run_file(folder, ds, seed, k, arm, cfob):
    fs = [f for f in glob.glob(os.path.join(folder, f"probs_small{arm}_{ds}_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f and ("_cfob_" in f) == cfob]
    assert len(fs) <= 1, fs
    return np.load(fs[0]) if fs else None


def wisig(ds, DS, names, n_tx, n_rx, per, raw_too):
    zrx = list(DS["rx_list"])
    assert sorted(zrx) == sorted(names), "receiver names differ: stop"
    EI = list(DS["equalized_list"]).index(0)
    U, UR, YL = {}, {}, {}
    for r, nm in enumerate(names):
        zi = zrx.index(nm)
        for d in (1, 2, 3, 4):
            xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(n_tx)]
            z = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs])
            YL[r, d] = np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)]).astype(int)
            U[r, d] = M7.band_features(z) if len(z) else np.zeros((0, M7.NT, 75), np.float32)
            if raw_too:
                UR[r, d] = M7.band_features(z, derot=False)
    for (dsn, seed), folder in SRC.items():
        if dsn != ds:
            continue
        for k in range(4):
            te = list(range(per * k, per * k + per))
            tr = [(r, d) for r in range(n_rx) if r not in te for d in (1, 2)]
            y_all = np.concatenate([YL[u] for u in tr])
            u_all = np.concatenate([np.full(len(YL[u]), u[0] * 10 + u[1]) for u in tr])
            p = np.random.RandomState(seed).permutation(len(y_all))
            n_va = int(np.ceil(0.3 * len(y_all)))
            vidx, tidx = p[:n_va], p[n_va:]
            runs = {"B0": run_file(folder, ds, seed, k, "T", False), "B2": run_file(folder, ds, seed, k, "P", False), "B2+M6": run_file(folder, ds, seed, k, "P", True)}
            ref = next(v for v in runs.values() if v is not None)
            names_c = [str(v) for v in ref["cond_names"]]
            ms = ref["cond"] == names_c.index("seen_same")
            assert np.array_equal(ref["label"][ms].astype(int), y_all[vidx]) and np.array_equal(ref["unit"][ms].astype(int), u_all[vidx]), \
                ("the training split is not reproduced", ds, seed, k)
            RES["checks"][f"{ds}_{seed}_r{k}"] = "split reproduced"
            F_all = np.concatenate([U[u] for u in tr])
            models = {v: M7.fit(F_all[tidx], y_all[tidx], n_tx, **kw) for v, kw in VARS.items()}
            del F_all
            mraw = M7.fit(np.concatenate([UR[u] for u in tr])[tidx], y_all[tidx], n_tx) if raw_too else None
            for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
                order = [(r, d) for r in te for d in days]
                y = np.concatenate([YL[u] for u in order])
                F = np.concatenate([U[u] for u in order])
                ev = {v: M7.evidence(F, m) for v, m in models.items()}
                if raw_too:
                    ev["raw"] = M7.evidence(np.concatenate([UR[u] for u in order]), mraw)
                o = RES["wisig"].setdefault(f"{ds}_{seed}", {}).setdefault(cn, {})
                o.setdefault("M7_alone", []).append(acc(ev["M7"], y))
                P = {}
                for b, z in runs.items():
                    if z is None:
                        continue
                    m = z["cond"] == names_c.index(cn)
                    assert np.array_equal(z["label"][m].astype(int), y), ("labels differ", ds, seed, k, cn, b)
                    P[b] = z["probs"][m].astype(np.float64)
                    o.setdefault(b, []).append(acc(P[b], y))
                    o.setdefault(f"{b}+M7", []).append(acc(M7.fuse(P[b], ev["M7"]), y))
                for v in ev:
                    if v != "M7":
                        o.setdefault(f"B2+M6+{v}", []).append(acc(M7.fuse(P["B2+M6"], ev[v]), y))
                if "B2" in P:
                    o.setdefault("B2+M6+second", []).append(acc(np.log(P["B2+M6"] + 1e-6) + np.log(P["B2"] + 1e-6), y))
        print("wisig", ds, seed, "done", flush=True)


DS = pickle.load(open(ms_pkl, "rb"))
wisig("ManySig", DS, MS_RX, 6, 12, 3, True)
del DS
DS = pickle.load(zipfile.ZipFile(mr_zip).open("ManyRx.pkl"))
wisig("ManyRx", DS, list(RSE.RX_NAMES), 10, 32, 8, False)
del DS
RES["wisig"] = {g: {cn: {k: float(np.mean(v)) for k, v in o.items()} for cn, o in c.items()} for g, c in RES["wisig"].items()}
RES["parameters"] = {"6 classes": M7.n_parameters(6), "8 classes": M7.n_parameters(8), "10 classes": M7.n_parameters(10)}
json.dump(RES, open(out, "w"), indent=1, ensure_ascii=False)
print("EXP110_DONE")
