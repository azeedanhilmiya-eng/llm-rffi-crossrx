# mechanism analysis, step 2 (rule registered 12-03 23:15): SNR vs content decomposition of TA's deficit on no-L-STF windows
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
F = np.load(sys.argv[2])
EDGES = [-np.inf, 0, 5, 10, 15, 20, np.inf]; NAMES = ["<0", "0-5", "5-10", "10-15", "15-20", ">=20"]
GRP = np.array([0, 1, 1, 2, 2, 2, 2, 0, 0, 2])   # CFO groups of experiment 53: {0,7,8}, {1,2}, {3,4,5,6,9}
MODEL = np.array(rse.RX_MODEL)
verdict = {}
for st in ("CR", "CRD"):
    g = lambda k: F[f"{st}_{k}"]
    y, pred, state, snrp, snr0, unit = g("y"), g("pred"), g("state"), g("snrp"), g("snr0"), g("unit")
    ok = pred == y; rx = unit // 10; no = state == 4; al = state == 0
    cal = al & (snr0 >= 10) & (snr0 <= 30)
    bias = float(np.median(snrp[cal] - snr0[cal]))
    print(f"=== {st}: {len(y)} windows, no-L-STF {int(no.sum())} ({100*no.mean():.1f} %)")
    print(f"   calibration on aligned windows (snr0 10-30 dB): median snr_p - snr0 = {bias:+.2f} dB; quartiles {np.percentile(snrp[cal] - snr0[cal], [25, 75]).round(2)}; "
          f"Spearman-like check: median snr_p for snr0 in 10-15 / 15-20 / 20-25 / 25-30 = "
          + " / ".join(f"{np.median(snrp[al & (snr0 >= a_) & (snr0 < a_ + 5)]):.1f}" for a_ in (10, 15, 20, 25)))
    s = snrp - bias if abs(bias) > 3 else snrp
    print(f"   snr_p used {'with' if abs(bias) > 3 else 'without'} bias correction")
    print("   snr_p percentiles 5/25/50/75/95: no-L-STF " + " ".join(f"{v:.1f}" for v in np.percentile(s[no], [5, 25, 50, 75, 95]))
          + " | aligned " + " ".join(f"{v:.1f}" for v in np.percentile(s[al], [5, 25, 50, 75, 95]))
          + " | weak " + " ".join(f"{v:.1f}" for v in np.percentile(s[state == 3], [5, 25, 50, 75, 95])))
    b = np.digitize(s, EDGES[1:-1])
    nb_stf = np.array([int((~no & (b == i)).sum()) for i in range(6)]); nb_no = np.array([int((no & (b == i)).sum()) for i in range(6)])
    grp_of = list(range(6))
    for i in range(5):   # merge bins with < 30 preamble windows into the next higher bin
        if sum(nb_stf[j] for j in range(6) if grp_of[j] == grp_of[i]) < 30:
            tgt = grp_of[i + 1]
            for j in range(6):
                if grp_of[j] == grp_of[i]:
                    grp_of[j] = tgt
    gb = np.array(grp_of)[b]
    print("   bin        n(STF) acc(STF) | n(noSTF) acc(noSTF) | share of TA's noSTF errors")
    A_std, tot = 0.0, 0
    for gid in sorted(set(grp_of)):
        label = "+".join(NAMES[j] for j in range(6) if grp_of[j] == gid)
        ms, mn = ~no & (gb == gid), no & (gb == gid)
        a_s = ok[ms].mean() if ms.any() else np.nan; a_n = ok[mn].mean() if mn.any() else np.nan
        A_std += (a_s * mn.sum()) if mn.any() else 0.0; tot += mn.sum()
        print(f"   {label:10s} {int(ms.sum()):6d}  {100*a_s:6.1f}  | {int(mn.sum()):6d}   {100*a_n:6.1f}    | {100*(~ok[mn]).sum()/max((~ok[no]).sum(),1):5.1f} %")
    A_stf, A_no, A_std = 100 * ok[~no].mean(), 100 * ok[no].mean(), 100 * A_std / tot
    gap = A_stf - A_no
    print(f"   A_stf {A_stf:.1f}, A_std {A_std:.1f}, A_no {A_no:.1f}: gap {gap:.1f} = SNR part {A_stf - A_std:.1f} ({100*(A_stf - A_std)/gap:.0f} %) + content part {A_std - A_no:.1f} ({100*(A_std - A_no)/gap:.0f} %)")
    verdict[st] = ((A_stf - A_std) / gap, (A_std - A_no) / gap)
    # report only
    print("   no-L-STF windows by receiver model: " + "; ".join(f"{m} {int((no & (MODEL[rx] == m)).sum())} of {int((MODEL[rx] == m).sum())} ({100*(no & (MODEL[rx] == m)).sum()/(MODEL[rx] == m).sum():.1f} %), TA acc {100*ok[no & (MODEL[rx] == m)].mean():.1f}" for m in ("N210", "B210", "X310")))
    cnt = sorted(((int((no & (rx == i)).sum()), i) for i in range(32)), reverse=True)[:6]
    print("   receivers with most no-L-STF windows (rx: n, TA acc on them, median snr_p): " + "; ".join(f"{i}: {n}, {100*ok[no & (rx == i)].mean():.0f}, {np.median(s[no & (rx == i)]):.1f}" for n, i in cnt))
    tr = (state == 2) & (g("D") <= -64) & (g("D") >= -150)
    if tr.any():
        print(f"   LTF matched filter check on truncated windows with D in [-150, -64] (n {int(tr.sum())}): peak median {np.median(g('ltf_pk')[tr]):.2f}; "
              f"peak position = 240 + D or 320 + D within 2 samples for {100*np.mean((np.abs(g('ltf_at')[tr] - 240 - g('D')[tr]) <= 2) | (np.abs(g('ltf_at')[tr] - 320 - g('D')[tr]) <= 2)):.0f} %")
    lt = g("ltf_pk") >= 0.6
    print(f"   LTF found (peak >= 0.6): no-L-STF {100*lt[no].mean():.1f} %, aligned {100*lt[al].mean():.1f} %; position percentiles 10/50/90 among no-L-STF with LTF: "
          + " ".join(str(int(v)) for v in np.percentile(g("ltf_at")[no & lt], [10, 50, 90])))
    for nm, lo, hi in (("snr_p<10", -np.inf, 10), ("10-20", 10, 20), (">=20", 20, np.inf)):
        mm = no & (s >= lo) & (s < hi)
        print(f"   no-L-STF {nm:8s}: LTF found n {int((mm & lt).sum())} acc {100*ok[mm & lt].mean() if (mm & lt).any() else float('nan'):.1f} | not found n {int((mm & ~lt).sum())} acc {100*ok[mm & ~lt].mean() if (mm & ~lt).any() else float('nan'):.1f}")
    dq = 10 * np.log10(g("q3") / g("q0"))
    print(f"   power last quarter / first quarter (dB), percentiles 10/50/90: no-L-STF " + " ".join(f"{v:+.1f}" for v in np.percentile(dq[no], [10, 50, 90]))
          + " | aligned " + " ".join(f"{v:+.1f}" for v in np.percentile(dq[al], [10, 50, 90])))
    for nm, mm in (("no-L-STF", no), ("with L-STF", ~no)):
        e = mm & ~ok
        print(f"   {nm}: TA errors {int(e.sum())}, predicted transmitter in the same CFO group as the true one: {100*np.mean(GRP[pred[e]] == GRP[y[e]]):.1f} % (random confusion ~31 %)")
msnr = all(v[0] >= 2 / 3 for v in verdict.values()); mcon = all(v[1] >= 2 / 3 for v in verdict.values())
print("=== reading (registered): M-SNR", msnr, "| M-CONTENT", mcon, "->", "M-SNR: aim at low SNR" if msnr else "M-CONTENT: aim at content without a preamble" if mcon else "both: report the shares")
