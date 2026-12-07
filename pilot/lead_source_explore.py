# Exploratory (not registered): where does clean's lead over the baselines come from? Per window category
# (cls0 aligned / cls1 exempt / cls1 re-aligned / cls2 no L-STF): share, accuracy of each reading, contribution to
# the overall difference (= share x accuracy difference, pooled over the 4 folds). Readings copied from exp38_eval.py.
import numpy as np
THR = 0.5; FOLDS = [0, 1, 2, 3]
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
P = {("ManyRx", 2023): dict(B="fsrB/fresh_B_r{r}.npz", BL="night_1124/manyrx_s2023/{m}_s2023_r{r}.npz",
                            T="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz", Tn="P-aug"),
     ("ManyRx", 2024): dict(B="fair_1123/s2024/fresh_B_r{r}.npz", BL="fair_1123/s2024/{m}_s2024_r{r}.npz",
                            T="fair_1123/s2024/fresh_p_r{r}.npz", Tn="old P"),
     ("ManyRx", 2025): dict(B="fair_1123/s2025/fresh_B_r{r}.npz", BL="fair_1123/s2025/{m}_s2025_r{r}.npz",
                            T="night_1124/p_s2025/fresh_p_r{r}.npz", Tn="old P")}
for s, Bp in ((2023, "fair_1123/manysig/fresh_B_r{r}.npz"), (2024, "night_1124/manysig/fresh_B_s2024_r{r}.npz"),
              (2025, "night_1124/manysig/fresh_B_s2025_r{r}.npz")):
    P[("ManySig", s)] = dict(B=Bp, BL="fair_1123/manysig/{m}_s2023_r{r}.npz" if s == 2023 else "night_1124/manysig/{m}_s%d_r{r}.npz" % s,
                             T="night_1129/exp38/fresh/fresh_paug_ManySig_s%d_r{r}.npz" % s, Tn="P-aug")
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
CATS = ["cls0 aligned", "cls1 exempt", "cls1 re-aligned", "cls2 no L-STF"]
for (ds, s), d in P.items():
    for st in ("CR", "CRD"):
        cat_all, ok = [], {k: [] for k in ["B", "B+align", "clean"] + list(BLS)}
        for r in FOLDS:
            B = np.load(d["B"].format(r=r)); T = np.load(d["T"].format(r=r))
            ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
            f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
            y = B[f"{st}_y"].astype(int); LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int)
            LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
            sh = np.zeros(len(y), bool); sh[ri] = True
            skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
            cls = B[f"{st}_cls"].astype(int)
            assert np.array_equal(sh, cls == 1)
            cat = np.where(cls == 2, 3, np.where(sh & skip, 1, np.where(sh, 2, 0)))
            b = LX.argmax(1); ba = np.where((sh & ~skip), LR.argmax(1), b)
            cl = np.where(cls == 2, T[f"{st}_logits"].argmax(1), ba)
            cat_all.append(cat); ok["B"].append(b == y); ok["B+align"].append(ba == y); ok["clean"].append(cl == y)
            for n, m in BLS.items():
                Z = np.load(d["BL"].format(m=m, r=r)); assert np.array_equal(Z[f"{st}_y"], B[f"{st}_y"])
                ok[n].append(Z[f"{st}_probs"].argmax(1) == y)
        cat = np.concatenate(cat_all); ok = {k: np.concatenate(v) for k, v in ok.items()}; N = len(cat)
        print(f"\n{ds} s{s} {st} (time path = {d['Tn']}); overall: " + "  ".join(f"{k} {100*v.mean():.2f}" for k, v in ok.items()))
        print(f"  {'category':16s} share  B     B+al  clean  ASKNet | contribution to clean-ASKNet; to clean-B")
        for c, nm in enumerate(CATS):
            m = cat == c
            a = {k: 100 * ok[k][m].mean() for k in ("B", "B+align", "clean", "ASKNet")}
            con = 100 * (ok["clean"][m].sum() - ok["ASKNet"][m].sum()) / N
            conB = 100 * (ok["clean"][m].sum() - ok["B"][m].sum()) / N
            print(f"  {nm:16s} {100*m.mean():5.2f} {a['B']:5.1f} {a['B+align']:5.1f} {a['clean']:5.1f}  {a['ASKNet']:5.1f}  | {con:+.2f}; {conB:+.2f}")
        print(f"  total clean-ASKNet {100*(ok['clean'].mean()-ok['ASKNet'].mean()):+.2f}; clean-B {100*(ok['clean'].mean()-ok['B'].mean()):+.2f}")
