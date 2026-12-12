"""exp117_lora_eval.py (2026-12-11, experiment 117, LoRa part; registered in 千问实验记录.md before any output existed).
Single pass (copy 0) of the phase-orbit network on Shen's LoRa backbone (S2 weights of experiment 113, evaluated with
shen_lora3.py --eval_from) versus the 9-copy model, both fused with M7 exactly as exp113_eval.py does (m7_lora features,
M7 fitted per seed on the network's own training split, fuse = log(p + 1e-6) + evidence).
  V1   the 9-copy softmax of this run = experiment 113's saved softmax (max |dp| <= 1e-4), every receiver and seed
  S2   (K1 + M7) - (K9 + M7) >= -1.0 on the 15 unseen receivers (per receiver the mean of seeds 0 and 1, then the mean)
  reported: K1 alone, K9 alone, S0, (K1 + M7) - S0, RTL 8 / other 7, per receiver, 95 % bootstrap interval of the S2
  difference (5000 resamples of receivers, RandomState(0)).
usage: python3 -B exp117_lora_eval.py <runs_exp117/lora> <runs_exp113/exp113> <lora_spec> <lora_ring> <out.md>
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
import m7_lora as ML  # noqa: E402

NEW, OLD, SPEC, RING, out = sys.argv[1:6]
assert not os.path.exists(out), f"{out} exists: not overwritten"
UNSEEN = [r for r in ML.TEST if r not in ML.TRAIN]
RTL8 = [f"rtl_{i}" for i in range(2, 10)]
OTHER7 = [r for r in UNSEEN if r not in RTL8]
assert len(UNSEEN) == 15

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

acc = lambda S, y: 100 * float((np.asarray(S).argmax(1) == y).mean())
A = {}
V1 = {}
for s in (0, 1):
    pn = np.load(os.path.join(NEW, f"probs_m2_hetero_s{s}.npz"), allow_pickle=False)
    po = np.load(os.path.join(OLD, f"probs_m2_hetero_s{s}.npz"), allow_pickle=False)
    p0 = np.load(os.path.join(OLD, f"probs_s0_hetero_s{s}.npz"), allow_pickle=False)
    sp = json.load(open(os.path.join(OLD, f"s0_hetero_s{s}.json")))["split"]
    np.random.seed(s)
    perm = np.random.permutation(len(YT))
    assert hashlib.md5(perm.astype(np.int64).tobytes()).hexdigest() == sp["perm_md5"], ("training split not reproduced", s)
    model = M7.fit(FT[perm[:sp["n_train"]]], YT[perm[:sp["n_train"]]], 10)
    V1[s] = max(float(np.abs(pn[f"p_{rx}"] - po[f"p_{rx}"]).max()) for rx in ML.TEST)
    assert V1[s] <= 1e-4, f"V1 failed for seed {s}: {V1[s]}"
    for rx in ML.TEST:
        F, y = FX[rx]
        assert np.array_equal(pn[f"y_{rx}"].astype(np.int64), y) and np.array_equal(p0[f"y_{rx}"].astype(np.int64), y)
        ev = M7.evidence(F, model)
        p9, p1, ps0 = (z.astype(np.float64) for z in (pn[f"p_{rx}"], pn[f"p1_{rx}"], p0[f"p_{rx}"]))
        for k, S in (("K9", p9), ("K1", p1), ("S0", ps0), ("K9 + M7", M7.fuse(p9, ev)), ("K1 + M7", M7.fuse(p1, ev))):
            A.setdefault(k, {}).setdefault(rx, []).append(acc(S, y))
    print("seed", s, "done", flush=True)

per = {k: {rx: float(np.mean(v)) for rx, v in d.items()} for k, d in A.items()}
mean = lambda k, rs: float(np.mean([per[k][r] for r in rs]))
diff = np.array([per["K1 + M7"][r] - per["K9 + M7"][r] for r in UNSEEN])
rng = np.random.RandomState(0)
bs = np.array([diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(5000)])
lo, hi = np.percentile(bs, [2.5, 97.5])
s2 = float(diff.mean())
RES = {"V1_max_dp": V1, "per_receiver": per, "S2_diff": s2, "S2_ci": [float(lo), float(hi)], "S2_holds": bool(s2 >= -1.0),
       "means": {k: {"unseen15": mean(k, UNSEEN), "rtl8": mean(k, RTL8), "other7": mean(k, OTHER7)} for k in per}}
json.dump(RES, open(out.replace(".md", ".json"), "w"), indent=1)
L = ["# 实验 117（LoRa）：Shen 骨干上相位轨道网络只跑一遍", "",
     f"- V1（9 份副本 = 实验 113 存的 softmax）：最大差 种子 0 {V1[0]:.1e}，种子 1 {V1[1]:.1e} → 通过", "",
     "| 模型 | 没见过的 15 台 | RTL 8 台 | 其余 7 台 |", "|---|---|---|---|"]
for k in ("S0", "K9", "K1", "K9 + M7", "K1 + M7"):
    m = RES["means"][k]
    L.append(f"| {k} | {m['unseen15']:.2f} | {m['rtl8']:.2f} | {m['other7']:.2f} |")
L += ["", f"- 判据 S2：(K1 + M7) − (K9 + M7) = {s2:+.2f} [{lo:+.2f}, {hi:+.2f}] → **{'成立' if s2 >= -1.0 else '不成立'}**（门槛 −1.0）",
      f"- 只报告：(K1 + M7) − S0 = {mean('K1 + M7', UNSEEN) - mean('S0', UNSEEN):+.2f}；K1 − K9 = {mean('K1', UNSEEN) - mean('K9', UNSEEN):+.2f}",
      "", "| 接收机 | S0 | K9 | K1 | K9 + M7 | K1 + M7 |", "|---|---|---|---|---|---|"]
for r in UNSEEN:
    L.append(f"| {r} | " + " | ".join(f"{per[k][r]:.2f}" for k in ("S0", "K9", "K1", "K9 + M7", "K1 + M7")) + " |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
