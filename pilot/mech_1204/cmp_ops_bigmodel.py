# 12-04 (user: "给我ops和大模型以及基线的对比"): descriptive comparison, not pre-registered. ManyRx, seed 2023, 4 folds,
# same CR / CRD windows for every model. Large-model full method = headline_paug.py's full() copied unchanged
# (B +2t + P-aug on bad windows); must reproduce 92.86 / 91.39. Paired bootstrap over 32 receivers (boot_e5, 5000, seed 0).
import json
import numpy as np
THR, TAU = 0.5, 10.0
def lg(p): return np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def full(B, f, PP, st):
    LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool); sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    fl = B[f"{st}_snr0"] < TAU
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(PP[f"{st}_logits"]), 0)).argmax(1)
def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return 100 * d[:, 1].sum() / d[:, 0].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
CN = ["seen_same", "seen_d34", "CR", "CRD"]
SMALL = {"T0": ("day_1203/exp48", "smallT_ManyRx_d64_noaug"), "TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"),
         "OPS": ("day_1204/exp62", "smallO_ManyRx_d64_noaug_m20s5_osup")}
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
OK, RX, ST = {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz"); Q = np.load(f"night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
    for st in ("CR", "CRD"):
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, D, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        OK.setdefault(("大模型完整方法", st), []).append(full(B, f, Q, st) == y)
        OK.setdefault(("大模型频谱读者 B", st), []).append(B[f"{st}_probs"].argmax(1) == y)
        OK.setdefault(("大模型时域读者 P-aug", st), []).append(Q[f"{st}_logits"].argmax(1) == y)
        for nm, m in BLS.items():
            Z = np.load(f"night_1124/manyrx_s2023/{m}_s2023_r{r}.npz"); assert np.array_equal(Z[f"{st}_y"].astype(int), y)
            OK.setdefault((nm, st), []).append(Z[f"{st}_probs"].argmax(1) == y)
        for nm, (d_, t_) in SMALL.items():
            Z = np.load(f"{d_}/ManyRx/probs_{t_}_r{r}_s2023.npz"); mm = Z["cond"] == CN.index(st)
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit)
            OK.setdefault((nm, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
OK = {k: np.concatenate(v) for k, v in OK.items()}; RX = {k: np.concatenate(v) for k, v in RX.items()}; ST = {k: np.concatenate(v) for k, v in ST.items()}
M = ["OPS", "TA", "T0", "大模型完整方法", "大模型频谱读者 B", "大模型时域读者 P-aug", "ASKNet", "WaveMLP", "IB-RFF", "FAN"]
out = {}
print("model | CR | CRD | CR by state aligned/late/trunc/weak/noLSTF")
for m in M:
    out[m] = dict(CR=float(100 * OK[(m, "CR")].mean()), CRD=float(100 * OK[(m, "CRD")].mean()),
                  state={st: [float(100 * OK[(m, st)][ST[st] == s].mean()) for s in range(5)] for st in ("CR", "CRD")})
    print(f"{m} | {out[m]['CR']:.2f} | {out[m]['CRD']:.2f} | " + " / ".join(f"{v:.1f}" for v in out[m]['state']['CR']) + " | CRD " + " / ".join(f"{v:.1f}" for v in out[m]['state']['CRD']))
print("OPS minus each (gain [95% CI], better/worse receivers):")
for m in M[1:]:
    line = f"  OPS - {m}:"
    for st in ("CR", "CRD"):
        g, lo, hi = boot(OK[("OPS", st)], OK[(m, st)], RX[st])
        per = np.array([OK[("OPS", st)][RX[st] == u].mean() - OK[(m, st)][RX[st] == u].mean() for u in np.unique(RX[st])])
        out.setdefault("diff", {})[f"{m}|{st}"] = [float(g), float(lo), float(hi), int((per > 1e-9).sum()), int((per < -1e-9).sum())]
        line += f"  {st} {g:+.2f} [{lo:+.2f}, {hi:+.2f}] ({(per > 1e-9).sum()}/{(per < -1e-9).sum()})"
    print(line)
print("state shares CR:", np.round(np.bincount(ST['CR'], minlength=5) / len(ST['CR']), 3))
json.dump(out, open("day_1204/cmp_ops_bigmodel.json", "w"), indent=1, ensure_ascii=False)
