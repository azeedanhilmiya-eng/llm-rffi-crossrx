"""Experiment 12 pre-check report (local, numpy only; rules registered in 千问实验记录.md before the run, amended
before the run after the code review).
Inputs: fresh_kd_r<r>.npz (qwen_lm_v9.py --stage fresh) and fresh_p_r<r>.npz (fresh_ext.py), r = 0..3, plus the local
per-packet files of the same models on the protocol sets (cross-check of the server outputs).
Rule 1 (train or not): zero-cost KD x P product routing (snr0 < 10 dB -> argmax(log p_KD + log p_P), else KD) gains
  >= +0.3 points over KD on BOTH CRf and CRDf, 4-fold means (gain over all packets of the set).
Report only (no decision): the same routing on seen_same / seen_d34 (training receivers: zero-target-data reference)
  and on CR / CRD (the packets the design was chosen on); hard routing and probability mean; per-receiver bootstrap;
  window types; the re-synchronisation control on flagged and shifted windows, split into truncated (D < -2) and
  late (D > 2) windows.
usage: python3 fresh_report.py FRESH_DIR LOCAL_KD_DIR LOCAL_P_DIR OUT.json
"""
import json
import sys

import numpy as np

SETS = ("seen_same", "seen_d34", "CR", "CRD", "CRf", "CRDf")
PROTO = ("seen_same", "seen_d34", "CR", "CRD")
TAU = 10.0
EXPECT_FLAGGED = {"CR": [605, 1333, 885, 1858], "CRD": [531, 1209, 1072, 2335]}   # design spec (bad_pkts.npz)
CLS = ("aligned", "shifted", "none")


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def boot_gain(per_rx, n_boot=5000, seed=0):
    """per_rx: list of (n, ok_base, ok_new) per receiver; pooled gain (points) and 95 % interval over receivers"""
    a = np.array(per_rx, float)
    g = 100 * (a[:, 2].sum() - a[:, 1].sum()) / a[:, 0].sum()
    rs = np.random.RandomState(seed)
    bs = []
    for _ in range(n_boot):
        i = rs.randint(0, len(a), len(a))
        bs.append(100 * (a[i, 2].sum() - a[i, 1].sum()) / a[i, 0].sum())
    return float(g), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def pct(ok):
    return float(100 * ok.mean()) if len(ok) else None


def main(fdir, kd_dir, p_dir, out_json):
    R = {"rules": {"tau_db": TAU, "rule1_min_gain": 0.3}, "folds": {}}
    per_rx = {s: {"prod": [], "hard": [], "mean": []} for s in SETS}
    gains = {s: {"prod": [], "hard": [], "mean": []} for s in SETS}
    RS = {s: {g: dict(n=0, base=0, rs=0, p=0, rs_alone=0) for g in ("all", "trunc", "late")} for s in SETS}
    for r in range(4):
        kd = np.load(f"{fdir}/fresh_kd_r{r}.npz")
        pp = np.load(f"{fdir}/fresh_p_r{r}.npz")
        fo = {"info_kd": json.loads(str(kd["info"])), "info_p": json.loads(str(pp["info"])), "sets": {}}
        lk = np.load(f"{kd_dir}/probs_lm_freq_sft_selacc_kd_r{r}_s2023.npz")
        lp = np.load(f"{p_dir}/probs_Qwen3.5-0.8B_pretrained_r{r}_s2023.npz")
        for s in SETS:
            y = kd[f"{s}_y"].astype(np.int64)
            for f in ("y", "unit", "k"):
                assert np.array_equal(kd[f"{s}_{f}"], pp[f"{s}_{f}"]), f"r{r} {s}: {f} differs between the two files"
            pK = kd[f"{s}_probs"].astype(np.float64)
            lK = np.log(np.maximum(pK, 1e-30))
            lP = lsm(pp[f"{s}_logits"].astype(np.float64))
            fl = kd[f"{s}_snr0"] < TAU
            cls = kd[f"{s}_cls"].astype(np.int64)
            Dest = kd[f"{s}_Dest"].astype(np.int64)
            rx = kd[f"{s}_unit"].astype(np.int64) // 10
            pk, pP = pK.argmax(1), lP.argmax(1)
            preds = {"prod": np.where(fl, (lK + lP).argmax(1), pk), "hard": np.where(fl, pP, pk),
                     "mean": np.where(fl, (pK + np.exp(lP)).argmax(1), pk)}
            okK, okP = pk == y, pP == y
            e = dict(n=int(len(y)), flagged=int(fl.sum()), flagged_share=float(100 * fl.mean()),
                     acc_KD=pct(okK), acc_P=pct(okP), acc_KD_flagged=pct(okK[fl]), acc_P_flagged=pct(okP[fl]),
                     acc_KD_unflagged=pct(okK[~fl]), acc_P_unflagged=pct(okP[~fl]))
            for m, pr in preds.items():
                ok = pr == y
                e[f"gain_{m}"] = float(100 * (ok.mean() - okK.mean()))
                e[f"acc_{m}_flagged"] = pct(ok[fl])
                gains[s][m].append(e[f"gain_{m}"])
                per_rx[s][m] += [(int((rx == q).sum()), int(okK[rx == q].sum()), int(ok[rx == q].sum()))
                                 for q in np.unique(rx)]
            e["by_window_type_flagged"] = {c: dict(n=int((fl & (cls == i)).sum()), KD=pct(okK[fl & (cls == i)]),
                                                   P=pct(okP[fl & (cls == i)]), prod=pct((preds["prod"] == y)[fl & (cls == i)]))
                                           for i, c in enumerate(CLS)}
            # re-synchronisation control (report only): flagged and shifted windows
            ri, rp = kd[f"{s}_rs_idx"].astype(np.int64), kd[f"{s}_rs_probs"].astype(np.float64)
            assert np.all(cls[ri] == 1) and len(ri) == int((cls == 1).sum())
            lRS_all = np.log(np.maximum(rp, 1e-30))
            e["flagged_shifted"] = {}
            for g, sel in (("all", fl[ri]), ("trunc", fl[ri] & (Dest[ri] < -2)), ("late", fl[ri] & (Dest[ri] > 2))):
                W, lRS = ri[sel], lRS_all[sel]
                v = dict(n=int(len(W)), base=int(okK[W].sum()), rs=int(((lK[W] + lRS).argmax(1) == y[W]).sum()),
                         p=int(((lK[W] + lP[W]).argmax(1) == y[W]).sum()), rs_alone=int((lRS.argmax(1) == y[W]).sum()))
                e["flagged_shifted"][g] = v
                for key in v:
                    RS[s][g][key] += v[key]
            if s in PROTO:   # cross-check the server outputs with the local per-packet files
                for nm, loc, own in (("KD", lk, pk), ("P", lp, pP)):
                    m = loc["cond"] == list(loc["cond_names"]).index(s)
                    assert np.array_equal(loc["label"][m].astype(np.int64), y), f"r{r} {s}: local {nm} file order differs"
                    assert np.array_equal(loc["unit"][m].astype(np.int64), kd[f"{s}_unit"].astype(np.int64)), \
                        f"r{r} {s}: local {nm} unit order differs"
                    e[f"local_{nm}_argmax_agreement"] = float((loc["probs"][m].astype(np.float64).argmax(1) == own).mean())
                if s in EXPECT_FLAGGED:
                    e["flagged_expected"] = EXPECT_FLAGGED[s][r]
            fo["sets"][s] = e
        R["folds"][r] = fo
    R["summary"] = {}
    for s in SETS:
        R["summary"][s] = {m: dict(mean_gain_4fold=float(np.mean(gains[s][m])), per_fold=gains[s][m],
                                   pooled_gain_and_95ci_over_receivers=boot_gain(per_rx[s][m]))
                           for m in ("prod", "hard", "mean")}
        R["summary"][s]["resync_control"] = {g: dict(v, net_KDxKDrs=v["rs"] - v["base"], net_KDxP=v["p"] - v["base"])
                                             for g, v in RS[s].items()}
    g1 = (R["summary"]["CRf"]["prod"]["mean_gain_4fold"], R["summary"]["CRDf"]["prod"]["mean_gain_4fold"])
    R["rule1"] = dict(gain_CRf=g1[0], gain_CRDf=g1[1], GO=bool(min(g1) >= 0.3))
    json.dump(R, open(out_json, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"rule1": R["rule1"]}, indent=1))
    for s in SETS:
        sm = R["summary"][s]
        ci = sm["prod"]["pooled_gain_and_95ci_over_receivers"]
        print(f"{s:9s} prod {sm['prod']['mean_gain_4fold']:+.3f} (folds " + " ".join(f"{g:+.2f}" for g in sm['prod']['per_fold'])
              + f"; pooled {ci[0]:+.3f} [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}])  hard {sm['hard']['mean_gain_4fold']:+.3f}"
              f"  mean {sm['mean']['mean_gain_4fold']:+.3f}  | resync " + "  ".join(
                  f"{g} n {v['n']} KDxKDrs {v['net_KDxKDrs']:+d} KDxP {v['net_KDxP']:+d}" for g, v in sm["resync_control"].items()))
    for r in range(4):
        print(f"fold {r}: " + "  ".join(
            f"{s} n {R['folds'][r]['sets'][s]['n']} fl {R['folds'][r]['sets'][s]['flagged']} KD {R['folds'][r]['sets'][s]['acc_KD']:.2f} "
            f"P {R['folds'][r]['sets'][s]['acc_P']:.2f}" for s in SETS))


if __name__ == "__main__":
    main(*sys.argv[1:5])
