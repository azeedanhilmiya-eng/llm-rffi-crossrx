"""exp113_eval.py (2026-12-10, experiment 113; registered in 千问实验记录.md; written before any output existed).
Shen's LoRa backbone: S0 (Shen's method on the rebuilt packets), S2 = S0 + M2 (server, shen_lora2.py), and M7 (m7_lora.py,
computed here from the saved test softmax; fitted per seed on the network's own training split).
  validity  S0, mean of seeds 0 and 1 on the 15 unseen receivers (single packet), within +-2.0 of 92.50; self-checks in the jsons
  L2        S2 - S0 > 0 and the 95 % bootstrap lower bound > 0 (15 unseen receivers; per receiver the mean of the two seeds;
            5000 resamples of receivers, RandomState(0), percentile interval). If S2 seed 1 was not run (registered rule after
            seed 0), L2 = failed.
  L3        (S0 + M7) - S0, the same.
  reported  (S2 + M7) - S0; M7 alone; RTL 8 (rtl_2..9) and the other 7; 5-packet fusion (edge_clf); the 5 seen receivers;
            receivers better / worse; epochs and minutes.
usage: python3 -E exp113_eval.py <runs dir> <lora_spec dir> <lora_ring dir> <out.md>   (run from pilot/baselines_run)
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
import m7_lora as ML  # noqa: E402

D, SPEC, RING, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
UNSEEN = [r for r in ML.TEST if r not in ML.TRAIN]
RTL8 = [f"rtl_{i}" for i in range(2, 10)]
OTHER7 = [r for r in UNSEEN if r not in RTL8]
SEEN = [r for r in ML.TEST if r in ML.TRAIN]
assert len(UNSEEN) == 15 and len(RTL8) == 8 and len(OTHER7) == 7


def run(kind, s):
    j = os.path.join(D, f"{kind}_hetero_s{s}.json")
    if not os.path.exists(j):
        return None
    return json.load(open(j)), np.load(os.path.join(D, f"probs_{kind}_hetero_s{s}.npz"))


RUNS = {(k, s): run(k, s) for k in ("s0", "m2") for s in (0, 1)}
assert RUNS["s0", 0] and RUNS["s0", 1], "S0 runs missing"
chk = {f"{k}_s{s}": sorted(r[0]["selfcheck"]) for (k, s), r in RUNS.items() if r}
for (k, s), r in RUNS.items():
    if r:
        need = {"rebuild", "cis_shape", "labels_saved"} | ({"tph"} if k == "m2" else set())
        assert need <= set(r[0]["selfcheck"]), ("self-checks missing", k, s)

# ---------------------------------------------------------------- M7 features (training packets once, test packets once)
FT, YT = [], []
for rx in ML.TRAIN:
    Z, y = ML.load_spec(SPEC, RING, f"{rx}_train")
    FT.append(ML.features_in_chunks(Z)), YT.append(y)
FT, YT = np.concatenate(FT), np.concatenate(YT)
FX = {}
for rx in ML.TEST:
    Z, y = ML.load_spec(SPEC, RING, f"{rx}_test")
    FX[rx] = (ML.features_in_chunks(Z), y)
print("features done", flush=True)


def fuse5(prob, y):
    fused = prob.copy()
    for d in range(10):
        pd = prob[y == d]
        fd = pd.copy()
        for k in range(5, len(pd)):
            fd[k] = pd[k - 5:k].mean(0)
        fused[y == d] = fd
    return fused


soft = lambda S: np.exp(S - S.max(1, keepdims=True)) / np.exp(S - S.max(1, keepdims=True)).sum(1, keepdims=True)
A = {}   # A[(model, metric)][rx] = list over seeds
seeds_m2_all = [s for s in (0, 1) if RUNS["m2", s]]
for s in (0, 1):
    sp = RUNS["s0", s][0]["split"]
    np.random.seed(s)
    perm = np.random.permutation(len(YT))
    assert hashlib.md5(perm.astype(np.int64).tobytes()).hexdigest() == sp["perm_md5"], ("training split not reproduced", s)
    tr = perm[:sp["n_train"]]
    model = M7.fit(FT[tr], YT[tr], 10)
    for rx in ML.TEST:
        F, y = FX[rx]
        ev = M7.evidence(F, model)
        nets = {"S0": RUNS["s0", s][1]}
        if RUNS["m2", s]:
            nets["S2"] = RUNS["m2", s][1]
        scores = {"M7 单独": ev}
        for k, z in nets.items():
            assert np.array_equal(z[f"y_{rx}"].astype(np.int64), y), ("labels differ", k, s, rx)
            p = z[f"p_{rx}"].astype(np.float64)
            scores[k] = np.log(p + 1e-6)
            scores[f"{k} + M7"] = M7.fuse(p, ev)
        for k, S in scores.items():
            P = soft(S)
            A.setdefault((k, "single"), {}).setdefault(rx, []).append(100 * float((P.argmax(1) == y).mean()))
            A.setdefault((k, "fused5"), {}).setdefault(rx, []).append(100 * float((fuse5(P, y).argmax(1) == y).mean()))
    print("seed", s, "done", flush=True)
# consistency: S0 / S2 single accuracies computed here = the jsons' (the softmax files and the jsons belong together)
for (k, s), r in RUNS.items():
    if r:
        name = {"s0": "S0", "m2": "S2"}[k]
        pos = [0, 1].index(s) if name == "S0" else seeds_m2_all.index(s)
        for rx in ML.TEST:
            assert abs(A[name, "single"][rx][pos] - 100 * r[0]["acc"][rx]["single"]) < 1e-6, ("json differs", k, s, rx)

per_rx = lambda k, m: {rx: float(np.mean(v)) for rx, v in A[k, m].items()}
mean_of = lambda d, rs: float(np.mean([d[r] for r in rs]))


def boot(diff):
    v = np.array([diff[r] for r in UNSEEN])
    rs = np.random.RandomState(0)
    b = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(5000)])
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


s0 = per_rx("S0", "single")
L = ["# 实验 113：主模型的两个模块迁到 Shen 的 LoRa 骨干（hetero 协议，单包准确率）", ""]
v_s0 = mean_of(s0, UNSEEN)
valid = abs(v_s0 - 92.50) <= 2.0
L += [f"- 有效性：S0 两个种子在没见过的 15 台上 {v_s0:.2f}（10 月复现 92.50，差 {v_s0 - 92.50:+.2f}）→ {'通过' if valid else '**不通过**'}；自检字段：{chk}", ""]
seeds_m2 = [s for s in (0, 1) if RUNS["m2", s]]
rows = [("S0（Shen 原版）", "S0"), ("S0 + M7", "S0 + M7"), ("M7 单独", "M7 单独")]
if seeds_m2:
    rows[1:1] = [("S2 = S0 + M2", "S2"), ("S2 + M7", "S2 + M7")]
L += ["| 模型 | 种子 | 没见过的 15 台 | RTL 8 台 | 其余 7 台 | 见过的 5 台 | 15 台，5 包融合 |", "|---|---|---|---|---|---|---|"]
for nm, k in rows:
    d, f5 = per_rx(k, "single"), per_rx(k, "fused5")
    ns = len(next(iter(A[k, "single"].values())))
    L.append(f"| {nm} | {ns} | {mean_of(d, UNSEEN):.2f} | {mean_of(d, RTL8):.2f} | {mean_of(d, OTHER7):.2f} | {mean_of(d, SEEN):.2f} | {mean_of(f5, UNSEEN):.2f} |")
L += ["", "## 按登记判读", ""]


def verdict(k):
    d = per_rx(k, "single")
    diff = {r: d[r] - s0[r] for r in UNSEEN}
    m, lo, hi = boot(diff)
    ok = m > 0 and lo > 0
    better, worse = sum(v > 0 for v in diff.values()), sum(v < 0 for v in diff.values())
    return ok, f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]，变好 {better} 台、变差 {worse} 台", diff


if len(seeds_m2) == 2:
    ok2, txt2, _ = verdict("S2")
    L.append(f"- **L2（M2 迁移成功）**：S2 − S0 = {txt2} → **{'成立' if ok2 else '不成立'}**")
elif seeds_m2 == [0]:
    L.append("- **L2（M2 迁移成功）**：**不成立**（种子 0 上 S2 比 S0 低 1.0 分以上，按登记的规则种子 1 没跑，定案）")
else:
    L.append("- L2：S2 没有结果")
ok3, txt3, _ = verdict("S0 + M7")
L.append(f"- **L3（M7 迁移成功）**：(S0 + M7) − S0 = {txt3} → **{'成立' if ok3 else '不成立'}**")
L += ["", "## 只报告", ""]
if seeds_m2:
    d = per_rx("S2 + M7", "single")
    if len(seeds_m2) == 2:
        _, txt4, _ = verdict("S2 + M7")
        L.append(f"- (S2 + M7) − S0 = {txt4}")
    else:
        L.append(f"- (S2 + M7) − S0（只有种子 0）= {mean_of(d, UNSEEN) - mean_of({r: A['S0', 'single'][r][0] for r in UNSEEN}, UNSEEN):+.2f}")
L.append(f"- M7 单独 − S0 = {mean_of(per_rx('M7 单独', 'single'), UNSEEN) - v_s0:+.2f}")
L += ["", "| 接收机 | S0 | " + (" S2 | S2 + M7 |" if seeds_m2 else "") + " S0 + M7 | M7 单独 |", "|---|---|" + ("---|---|" if seeds_m2 else "") + "---|---|"]
for rx in ML.TEST:
    cols = [per_rx("S0", "single")[rx]] + ([per_rx("S2", "single")[rx], per_rx("S2 + M7", "single")[rx]] if seeds_m2 else []) + \
           [per_rx("S0 + M7", "single")[rx], per_rx("M7 单独", "single")[rx]]
    L.append(f"| {rx}{'（见过）' if rx in ML.TRAIN else ''} | " + " | ".join(f"{v:.2f}" for v in cols) + " |")
L.append("")
for (k, s), r in sorted(RUNS.items()):
    if r:
        L.append(f"- {k} 种子 {s}：{r[0]['epochs_run']} 轮，{r[0]['minutes']} 分钟")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
