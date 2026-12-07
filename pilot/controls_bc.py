"""Experiment 26 (pre-registered in 千问实验记录.md, 2026-11-24): is "x P on bad windows" just one more vote, and can
plain multi-model voting reach our full method? ManyRx, 4 folds, local, existing per-packet outputs only. Numpy only.
Reading = the transmitter-aware rule of fsr_txaware.py (same code path, f_t from B's seen_same of the same seed/fold).
26-B partner swap: B+2t, then on flagged windows (L-STF periodicity SNR < 10 dB) x partner Q in {P (same seed),
     random-init time Qwen (seed 2023 only), B of the other seed, ASKNet, WaveMLP, IB-RFF, FAN (same seed, plain)}.
26-C voting: product of plain probabilities over all packets: ASKNet x 3 seeds, 4 baselines (same seed), 12 baseline
     models, B x 2 / 3 seeds (no reading); compared with our full method B+2t+3 of each seed.
Run from results/4090: python3 ../../controls_bc.py --out night_1124/exp26.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=5000)
a = ap.parse_args()
THR, TAU, SETS, RD = 0.5, 10.0, ("CR", "CRD"), (0, 1, 2, 3)
BL = ("asknet", "wavemlp", "ibrff", "fan")
SEED = {
    2023: dict(B="fsrB/fresh_B_r{r}.npz", P="qwen_lm_v9/fresh/fresh_p_r{r}.npz",
               bl="night_1124/manyrx_s2023/{m}_s2023_r{r}.npz",
               prand="qwen_pilot/probs_Qwen3.5-0.8B_random_r{r}_s2023.npz"),
    2024: dict(B="fair_1123/s2024/fresh_B_r{r}.npz", P="fair_1123/s2024/fresh_p_r{r}.npz",
               bl="fair_1123/s2024/{m}_s2024_r{r}.npz"),
    2025: dict(B="fair_1123/s2025/fresh_B_r{r}.npz", P="night_1124/p_s2025/fresh_p_r{r}.npz",
               bl="fair_1123/s2025/{m}_s2025_r{r}.npz"),
}
OTHER_B = {2023: 2024, 2024: 2023}


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def load(path, r):
    return np.load(path.format(r=r), allow_pickle=True)


# ---------------------------------------------------------------- per seed, fold, set: log-prob views of every model
V = {}   # (seed, r, set) -> dict
for s, F in SEED.items():
    for r in RD:
        B = load(F["B"], r)
        ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
        f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
        P = load(F["P"], r)
        PR = load(F["prand"], r) if "prand" in F else None
        for st in SETS:
            y = B[f"{st}_y"].astype(int)
            LX = lg(B[f"{st}_probs"])
            ri = B[f"{st}_rs_idx"].astype(int)
            LR = np.zeros_like(LX)
            LR[ri] = lg(B[f"{st}_rs_probs"])
            sh = np.zeros(len(y), bool)
            sh[ri] = True
            skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
            v = dict(y=y, rx=B[f"{st}_unit"].astype(int) // 10, fl=B[f"{st}_snr0"] < TAU, reread=sh & ~skip,
                     B2t=LX + np.where((sh & ~skip)[:, None], LR, 0), BX=LX)
            for fld in ("y", "unit", "k"):
                assert np.array_equal(P[f"{st}_{fld}"], B[f"{st}_{fld}"]), (s, r, st, "P", fld)
            v["P"] = lsm(P[f"{st}_logits"])
            for m in BL:
                z = load(F["bl"].replace("{m}", m), r)
                for fld in ("y", "unit", "k"):
                    assert np.array_equal(z[f"{st}_{fld}"], B[f"{st}_{fld}"]), (s, r, st, m, fld)
                v[m] = lg(z[f"{st}_probs"])
            if PR is not None:
                ci = list(PR["cond_names"]).index(st)
                msk = PR["cond"] == ci
                assert np.array_equal(PR["label"][msk], y) and np.array_equal(PR["unit"][msk], B[f"{st}_unit"])
                v["Prand"] = lg(PR["probs"][msk])
            V[(s, r, st)] = v

acc, prx, OUT = {}, {}, {"partner": {}, "flagged": {}, "voting": {}, "cost": {}, "compare": {}}


def record(key, s, r, st, L):
    v = V[(s, r, st)]
    ok = L.argmax(1) == v["y"]
    acc.setdefault(key + (st,), []).append(float(100 * ok.mean()))
    d = prx.setdefault(key + (st,), {})
    for q in np.unique(v["rx"]):
        d[(r, int(q))] = (int((v["rx"] == q).sum()), int(ok[v["rx"] == q].sum()))
    return ok


def boot(k1, k2):
    A, B_ = prx[k1], prx[k2]
    d = np.array([[A[q][0], A[q][1] - B_[q][1]] for q in sorted(A)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(a.n_boot))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


# ---------------------------------------------------------------- 26-B partner swap (seeds 2023, 2024)
for s in (2023, 2024):
    partners = ["P", "Prand", "Bother"] + list(BL) if s == 2023 else ["P", "Bother"] + list(BL)
    for r in RD:
        for st in SETS:
            v = V[(s, r, st)]
            record(("B+2t", s), s, r, st, v["B2t"])
            fl = v["fl"]
            flk = OUT["flagged"].setdefault(f"{s}|{st}", {})
            okB = v["B2t"].argmax(1) == v["y"]
            flk.setdefault("B+2t", [0, 0])
            flk["B+2t"][0] += int(fl.sum()); flk["B+2t"][1] += int(okB[fl].sum())
            for q in partners:
                LQ = V[(OTHER_B[s], r, st)]["BX"] if q == "Bother" else v[q]
                ok = record(("B+2t+" + q, s), s, r, st, v["B2t"] + np.where(fl[:, None], LQ, 0))
                okq = LQ.argmax(1) == v["y"]
                for nm, o in ((q + " alone", okq), ("B+2t x " + q, ok)):
                    flk.setdefault(nm, [0, 0])
                    flk[nm][0] += int(fl.sum()); flk[nm][1] += int(o[fl].sum())
    for st in SETS:
        OUT["partner"][f"{s}|{st}"] = {q: float(np.mean(acc[("B+2t+" + q, s, st)])) for q in partners}
        OUT["partner"][f"{s}|{st}"]["none (B+2t)"] = float(np.mean(acc[("B+2t", s, st)]))
        for q in partners[1:]:
            OUT["compare"][f"26B|{s}|{st}|P - {q}"] = boot(("B+2t+P", s, st), ("B+2t+" + q, s, st))
    OUT["flagged"] = {k: {n: round(100 * c / t, 2) for n, (t, c) in d.items()} for k, d in OUT["flagged"].items()} \
        if s == 2024 else OUT["flagged"]

# ---------------------------------------------------------------- 26-C voting vs our full method (seeds 2023-2025)
for s in SEED:
    for r in RD:
        for st in SETS:
            v = V[(s, r, st)]
            record(("ours B+2t+3", s), s, r, st, v["B2t"] + np.where(v["fl"][:, None], v["P"], 0))
            record(("vote 4 baselines", s), s, r, st, sum(v[m] for m in BL))
            for m in BL:
                record((m + " X", s), s, r, st, v[m])
            OUT["cost"].setdefault(f"{s}|{st}", []).append(
                dict(reread=float(v["reread"].mean()), flagged=float(v["fl"].mean())))
for r in RD:
    for st in SETS:
        vs = [V[(s, r, st)] for s in SEED]
        for s in SEED:   # cross-seed ensembles are one model set; record them under every seed for paired comparisons
            record(("vote ASKNet x3", s), s, r, st, sum(v["asknet"] for v in vs))
            record(("vote 12 baselines", s), s, r, st, sum(v[m] for v in vs for m in BL))
            record(("vote B x2 (2023,2024)", s), s, r, st, vs[0]["BX"] + vs[1]["BX"])
            record(("vote B x3", s), s, r, st, sum(v["BX"] for v in vs))
VOTES = ("vote ASKNet x3", "vote 4 baselines", "vote 12 baselines", "vote B x2 (2023,2024)", "vote B x3")
for st in SETS:
    for s in SEED:
        OUT["voting"][f"{s}|{st}"] = {k: float(np.mean(acc[(k, s, st)])) for k in ("ours B+2t+3",) + VOTES
                                     + tuple(m + " X" for m in BL)}
        for k in VOTES:
            OUT["compare"][f"26C|{s}|{st}|ours - {k}"] = boot(("ours B+2t+3", s, st), (k, s, st))
OUT["cost"] = {k: dict(reread=float(np.mean([c["reread"] for c in L])), flagged=float(np.mean([c["flagged"] for c in L])))
               for k, L in OUT["cost"].items()}
json.dump(OUT, open(a.out, "w"), indent=1)

print("== 26-B partner on flagged windows (4-fold mean CR / CRD)")
for s in (2023, 2024):
    for q in OUT["partner"][f"{s}|CR"]:
        print(f"  s{s} {q:12s} {OUT['partner'][f'{s}|CR'][q]:.2f} / {OUT['partner'][f'{s}|CRD'][q]:.2f}")
print("== flagged-window accuracy (pooled)")
for k, d in OUT["flagged"].items():
    if isinstance(d, dict) and all(isinstance(x, (int, float)) for x in d.values()):
        print("  " + k + ": " + "  ".join(f"{n} {x:.1f}" for n, x in d.items()))
    else:
        print("  " + k + ": " + "  ".join(f"{n} {100 * c / t:.1f}" for n, (t, c) in d.items()))
print("== 26-C voting (4-fold mean CR / CRD)")
for s in SEED:
    print(f"  s{s}: " + "  ".join(f"{k} {OUT['voting'][f'{s}|CR'][k]:.2f}/{OUT['voting'][f'{s}|CRD'][k]:.2f}"
                                  for k in ("ours B+2t+3",) + VOTES))
print("== paired comparisons (gain [95 % CI] over receivers)")
for k, d in OUT["compare"].items():
    print(f"  {k:45s} {d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]")
print("== cost: share of windows re-read by B / read by P")
for k, d in OUT["cost"].items():
    print(f"  {k}: re-read {100 * d['reread']:.1f} %  flagged {100 * d['flagged']:.1f} %")
print(f"-> {a.out}")
