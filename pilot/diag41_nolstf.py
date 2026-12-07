"""On windows with no L-STF run and SNR0<10 (where ours = B+P, clean = P only): accuracy of B, P, B+P per fold."""
import numpy as np, sys
src = open("/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/diag41_ours_vs_clean.py").read().split("def boot(")[0]
exec(src)
RXM = ["N210"]*5+["B210","N210","N210","B210","N210","B210","B210","B210","N210","B210","B210"]+["N210"]*7+["X310"]*9
for ds in ("ManyRx", "ManySig"):
    for st in ("CRD",):
        print(f"\n{ds} {st}: windows with no L-STF run and SNR0<10 (3-seed mean)")
        for r in FOLDS:
            a = []
            for s in SEEDS:
                P = PATHS[(ds, s)]
                B = np.load(P["B"].format(r=r)); Q = np.load(P.get("Q", QDEF.replace("{ds}", ds).replace("{s}", str(s))).format(r=r))
                y = B[f"{st}_y"].astype(int); m = (B[f"{st}_cls"].astype(int) == 2) & (B[f"{st}_snr0"] < TAU)
                LX = lg(B[f"{st}_probs"]); LP = lsm(Q[f"{st}_logits"])
                pb, pp, pbp = LX.argmax(1), LP.argmax(1), (LX + LP).argmax(1)
                pB = np.exp(LX).max(1); pP = np.exp(LP).max(1)
                bw = m & (pb != y)
                a.append([m.sum(), m.mean()*100, (pb == y)[m].mean()*100, (pp == y)[m].mean()*100, (pbp == y)[m].mean()*100,
                          np.median(pB[bw]), np.median(pP[m & (pp != y)]), ((pbp != y) & (pp == y) & m).sum(), ((pbp == y) & (pp != y) & m).sum()])
            a = np.array(a, float).mean(0)
            print(f"  fold {r+1}: n={a[0]:5.0f} ({a[1]:4.1f}% of windows) | acc B {a[2]:5.1f}  P {a[3]:5.1f}  B+P {a[4]:5.1f} (B+P - P {a[4]-a[3]:+.1f})"
                  f" | median top prob when wrong: B {a[5]:.3f}, P {a[6]:.3f} | B flips P right->wrong {a[7]:.0f}, wrong->right {a[8]:.0f}")
# receiver 28 detail
print("\nManyRx CRD fold 4, receiver 28 (model %s), no-L-STF SNR0<10 windows:" % RXM[28])
for s in SEEDS:
    P = PATHS[("ManyRx", s)]
    B = np.load(P["B"].format(r=3)); Q = np.load(P.get("Q", QDEF.replace("{ds}", "ManyRx").replace("{s}", str(s))).format(r=3))
    st = "CRD"; y = B[f"{st}_y"].astype(int); rx = B[f"{st}_unit"].astype(int)//10
    m = (B[f"{st}_cls"].astype(int) == 2) & (B[f"{st}_snr0"] < TAU) & (rx == 28)
    LX = lg(B[f"{st}_probs"]); LP = lsm(Q[f"{st}_logits"])
    print(f"  seed {s}: n={m.sum()}  B {100*(LX.argmax(1)==y)[m].mean():.1f}  P {100*(LP.argmax(1)==y)[m].mean():.1f}  B+P {100*((LX+LP).argmax(1)==y)[m].mean():.1f}")
print("fold-4 test receivers and models:", [(u, RXM[u]) for u in range(24, 32)])
