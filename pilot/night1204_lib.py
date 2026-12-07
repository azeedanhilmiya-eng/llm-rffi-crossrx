"""Shared loading and statistics for the evaluations of experiments 70-75 (overnight queue of 2026-12-04, pre-registered in
千问实验记录.md). Written before any of their outputs existed. Run the evaluation scripts in results/4090 (or in a stand-in
tree with the same layout, given by --base).
Windows: the fresh window sets of every fold (fsrB for ManyRx, fair_1123/manysig for ManySig); state 0 aligned, 1 late,
2 truncated, 3 weak (snr0 < 10), 4 no L-STF (cls 2); hard = 3 + 4. Receiver id = fold * 100 + unit // 10.
Paired bootstrap over receivers (5000, RandomState(0)); pooling several seeds keeps a receiver's windows of every seed together."""
import json
import os

import numpy as np

CN, SETS = ["seen_same", "seen_d34", "CR", "CRD"], ("CR", "CRD")
BDIR = {"ManyRx": "fsrB", "ManySig": "fair_1123/manysig"}
SUBS = {"all": (0, 1, 2, 3, 4), "hard": (3, 4), "aligned": (0,), "weak": (3,), "no L-STF": (4,)}

_T = dict(arm="T", wd=0.0, label_smooth=0.0)
_O = dict(arm="O", orbit_max=20, orbit_step=5, orbit_loss="sup", wd=1e-4, label_smooth=0.1)
# arm -> (tag after the dataset name, required args)
ARMS = {
    "T0": ("d64_noaug", dict(_T, shift_aug=0.0)),
    "TAc20": ("d64_saug_circ", dict(_T, shift_aug=0.5, shift_mode="circ", shift_min=3, shift_max=20)),
    "TQ10": ("d64_saug_quad_sr1-10", dict(_T, shift_aug=0.5, shift_mode="quad", shift_min=1, shift_max=10)),
    "TQ20": ("d64_saug_quad", dict(_T, shift_aug=0.5, shift_mode="quad", shift_min=3, shift_max=20)),
    "TQ40": ("d64_saug_quad_sr6-40", dict(_T, shift_aug=0.5, shift_mode="quad", shift_min=6, shift_max=40)),
    "TQ80": ("d64_saug_quad_sr12-80", dict(_T, shift_aug=0.5, shift_mode="quad", shift_min=12, shift_max=80)),
    "TPh20": ("d64_saug_phs", dict(_T, shift_aug=0.5, shift_mode="phs", shift_min=3, shift_max=20)),
    "TMag3": ("d64_saug_mag3", dict(_T, shift_aug=0.5, shift_mode="mag", mag_db=3.0)),
    "TMag6": ("d64_saug_mag6", dict(_T, shift_aug=0.5, shift_mode="mag", mag_db=6.0)),
    "OPSR": ("d64_noaug_m20s5_osup_reg", dict(_O, shift_aug=0.0)),
    "OPSRQ": ("d64_saug_quad_m20s5_osup_reg", dict(_O, shift_aug=0.5, shift_mode="quad", shift_min=3, shift_max=20)),
}


def where(arm, ds, seed):
    """folder (relative to base) holding an arm's outputs for one dataset and seed"""
    if seed in (2026, 2027):
        return f"night_1204/exp74/{ds}"
    if arm in ("T0", "TAc20", "TQ20"):
        if ds == "ManyRx":
            return "day_1204/exp68/ManyRx" if seed == 2023 else "day_1204/exp69/ManyRx"
        return "day_1204/exp69/ManySig" if seed == 2023 else "night_1204/exp70/ManySig"
    if arm in ("TQ10", "TQ40", "TQ80"):
        return f"night_1204/exp70/{ds}"
    if arm in ("TPh20", "TMag3", "TMag6"):
        return f"night_1204/exp73/{ds}"
    if arm == "OPSR":
        if ds == "ManyRx":
            return "day_1204/exp63/ManyRx" if seed == 2023 else "day_1204/exp64/ManyRx"
        return "day_1204/exp64/ManySig" if seed == 2023 else "night_1204/exp72/ManySig"
    if arm == "OPSRQ":
        return f"night_1204/exp72/{ds}"
    raise KeyError(arm)


def tag(arm, ds):
    return f"small{ARMS[arm][1]['arm']}_{ds}_{ARMS[arm][0]}"


class Setting:
    """windows of one dataset and seed (4 folds) and the per-window correctness of every arm loaded into it"""

    def __init__(self, base, ds, seed):
        self.base, self.ds, self.seed = base, ds, seed
        self.W, self.OK, self.info = {}, {}, {}
        RX, ST = {}, {}
        for r in range(4):
            B = np.load(os.path.join(base, BDIR[ds], f"fresh_B_r{r}.npz"))
            for i, st in enumerate(CN):
                if st not in SETS:
                    continue
                y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
                cls, D, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
                self.W[(r, st)] = (i, y, unit)
                RX.setdefault(st, []).append(r * 100 + unit // 10)
                ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
        self.RX = {k: np.concatenate(v) for k, v in RX.items()}
        self.ST = {k: np.concatenate(v) for k, v in ST.items()}

    def has(self, arm, folder=None):
        d = os.path.join(self.base, folder or where(arm, self.ds, self.seed))
        return all(os.path.exists(os.path.join(d, f"{tag(arm, self.ds)}_r{r}_s{self.seed}.json")) for r in range(4))

    def load(self, arm, folder=None, name=None):
        d = os.path.join(self.base, folder or where(arm, self.ds, self.seed))
        name = name or arm
        ok = {}
        for r in range(4):
            t = f"{tag(arm, self.ds)}_r{r}_s{self.seed}"
            J = json.load(open(os.path.join(d, t + ".json")))
            A = J["args"]
            assert A["round"] == r and A["seed"] == self.seed and A["dataset"] == self.ds and not A["max_steps"], (t, "run identity")
            for k, v in ARMS[arm][1].items():
                got = A.get(k, {"shift_mode": "zero", "mag_db": None}.get(k))
                assert (abs(got - v) < 1e-12) if isinstance(v, float) and got is not None else got == v, (t, k, got, v)
            self.info[f"{name}|r{r}"] = dict(epochs=len(J.get("history", [])), selfcheck=J.get("selfcheck", {}))
            Z = np.load(os.path.join(d, f"probs_{t}.npz"))
            for st in SETS:
                i, y, unit = self.W[(r, st)]
                mm = Z["cond"] == i
                assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (t, st)
                ok.setdefault(st, []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
        self.OK[name] = {st: np.concatenate(v) for st, v in ok.items()}
        return self

    def acc(self, name):
        """{st: [all, aligned, late, truncated, weak, no L-STF, hard]} in percent"""
        o = {}
        for st in SETS:
            k, s = self.OK[name][st], self.ST[st]
            o[st] = [float(100 * k.mean())] + [float(100 * k[s == j].mean()) for j in range(5)] + [float(100 * k[np.isin(s, (3, 4))].mean())]
        return o


def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return [float(100 * d[:, 1].sum() / d[:, 0].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def diff(settings, m1, m2, sub, st):
    """m1 - m2 on the windows of state group `sub`, pooled over the given settings (same dataset): [point, low, high]"""
    o1, o2, rx = [], [], []
    for S in settings:
        msk = np.isin(S.ST[st], SUBS[sub])
        o1.append(S.OK[m1][st][msk])
        o2.append(S.OK[m2][st][msk])
        rx.append(S.RX[st][msk])
    return boot(np.concatenate(o1), np.concatenate(o2), np.concatenate(rx))


def pooled_acc(settings, name, sub, st):
    k = np.concatenate([S.OK[name][st][np.isin(S.ST[st], SUBS[sub])] for S in settings])
    return float(100 * k.mean())


fm = lambda d: f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"  # noqa: E731
