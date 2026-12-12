"""exp110_check_local.py (2026-12-10, experiment 110 part C): the offline numbers of the two runs that are repeated on the
server with the integrated runners (small_run29.py --m7, wifirffi_run10.py --m7), and, when the server's outputs are given,
the comparison. Run A: WiSig ManySig seed 2023 fold 0, B2 + M6 (M2 1-5). Run B: WiFi_RFFI wired, training receiver 2,
seed 0, B2 + M6. Offline = m7_inv applied to a run's saved probabilities with the run's training split.
usage: python3 -E exp110_check_local.py <ManySig.pkl> <wired npz> [<server ManySig npz> <server ManySig json> <server wifi npz> <server wifi json>]
"""
import json, os, pickle, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
pkl, npz = sys.argv[1:3]
srv = sys.argv[3:7] if len(sys.argv) >= 7 else None
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
acc = lambda s, y: float(100 * (s.argmax(1) == y).mean())


def manysig(probs_path):
    DS = pickle.load(open(pkl, "rb"))
    zrx = list(DS["rx_list"]); EI = list(DS["equalized_list"]).index(0)
    U, YL = {}, {}
    for r, nm in enumerate(MS_RX):
        zi = zrx.index(nm)
        for d in (1, 2, 3, 4):
            xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(6)]
            U[r, d] = M7.band_features(np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs]))
            YL[r, d] = np.repeat(np.arange(6), 100)
    te = [0, 1, 2]
    tr = [(r, d) for r in range(12) if r not in te for d in (1, 2)]
    y_all = np.concatenate([YL[u] for u in tr])
    p = np.random.RandomState(2023).permutation(len(y_all))
    tidx = p[int(np.ceil(0.3 * len(y_all))):]
    model = M7.fit(np.concatenate([U[u] for u in tr])[tidx], y_all[tidx], 6)
    z = np.load(probs_path)
    names = [str(v) for v in z["cond_names"]]
    out = {}
    for cn, units in (("seen_d34", [(r, d) for r in range(12) if r not in te for d in (3, 4)]), ("CR", [(r, d) for r in te for d in (1, 2)]), ("CRD", [(r, d) for r in te for d in (3, 4)])):
        m = z["cond"] == names.index(cn)
        y = np.concatenate([YL[u] for u in units])
        assert np.array_equal(z["label"][m].astype(int), y)
        s = M7.fuse(z["probs"][m].astype(np.float64), M7.evidence(np.concatenate([U[u] for u in units]), model))
        out[cn] = dict(plain=acc(z["probs"][m].astype(np.float64), y), m7=acc(s, y), pred=s.argmax(1))
        if "probs_m7" in z.files:
            out[cn]["runner_pred"] = z["probs_m7"][m].argmax(1)
    return out


def wifi(probs_path):
    Zf = np.load(npz)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
    C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(DEVS):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = M7.band_features(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    i = list(range(500)); random.seed(0); random.shuffle(i); P = np.array(i)
    model = M7.fit(np.concatenate([C[2, ci][P[:300]] for ci in range(10)]), np.repeat(np.arange(10), 300), 10)
    z = np.load(probs_path)
    out = {}
    for t in (1, 3, 4, 5):
        y = np.repeat(np.arange(10), 450)
        assert np.array_equal(z[f"y_rx{t}"].astype(int), y)
        s = M7.fuse(z[f"rx{t}"].astype(np.float64), M7.evidence(np.concatenate([C[t, ci][P[50:]] for ci in range(10)]), model))
        out[t] = dict(plain=acc(z[f"rx{t}"].astype(np.float64), y), m7=acc(s, y), pred=s.argmax(1))
        if f"m7_rx{t}" in z.files:
            out[t]["runner_pred"] = z[f"m7_rx{t}"].argmax(1)
    return out


A = manysig(srv[0] if srv else "runs_exp104/ManySig_s2023/probs_smallP_ManySig_d64_noaug_osup_pk9sr1-5_cfob_r0_s2023.npz")
B = wifi(srv[2] if srv else "runs_exp102/exp102w/probs_wr_P_tr2_pk9sr3-20_osup_cfob_s0.npz")
print("offline, run A (ManySig 2023 fold 0, B2 + M6):", {c: (round(v["plain"], 2), round(v["m7"], 2)) for c, v in A.items()})
print("offline, run B (wired, tr2, s0, B2 + M6): ", {t: (round(v["plain"], 2), round(v["m7"], 2)) for t, v in B.items()})
if srv:
    ja, jb = json.load(open(srv[1])), json.load(open(srv[3]))
    ea = list(ja["res"].values())[0]
    print("runner, run A: plain", {c: round(ea["cond"][c]["overall"]["all"], 2) for c in A}, "with M7", {c: round(ea["cond_m7"][c]["overall"]["all"], 2) for c in A})
    print("runner, run B: plain", {t: round(jb["results"][str(t)]["acc"], 2) for t in B}, "with M7", {t: round(jb["results"][str(t)]["m7_acc"], 2) for t in B})
    print("decisions identical (runner's fused argmax vs offline on the same run):",
          {c: bool(np.array_equal(v["pred"], v["runner_pred"])) for c, v in A.items()}, {t: bool(np.array_equal(v["pred"], v["runner_pred"])) for t, v in B.items()})
    print("share of equal decisions:", {c: round(float((v["pred"] == v["runner_pred"]).mean()), 5) for c, v in A.items()}, {t: round(float((v["pred"] == v["runner_pred"]).mean()), 5) for t, v in B.items()})
