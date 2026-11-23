"""Run an UNMODIFIED baseline main.py (IB-RFF / FAN) with the blind receiver LO alignment hooked into its data
loading (2026-11-08; the module is added on the baseline's own pipeline, not re-implemented).

main.py imports load_single_dataset(dataset, rx_index, date_index, tx_num, is_eq) by name and calls it once per
(receiver, day) unit; the hook replaces that name in main's namespace:
  --align none   the original loader (control arm; must reproduce the plain runs)
  --align align  every unit is shifted by -(its blind LO offset) after loading. Offsets: per-packet CFO from the L-STF
                 (lag 100, unwrapped with lag 20) of the unit's own unlabeled signals -> CFO density -> the TRAINING
                 units (training receivers x training days) are aligned to each other (3 iterations, common.py
                 cfo_group_reference); every TEST unit (test receivers x days 1-4) is aligned to that same reference
                 using only its own unlabeled signals. No labels of test receivers are used anywhere.
  --eq SUBSET    which WiSig subset the loader reads (main.py hard-codes 'non_equalized'; 'equalized' swaps it)
Weights are written to WORKDIR/weights (main.py uses a relative path), so arms never overwrite each other; the code
directory only has to be importable.
usage: python align_run.py --code DIR --workdir DIR --align none|align [--eq non_equalized|equalized] -- MAIN_ARGS
"""
import argparse
import json
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--align", choices=["none", "align"], required=True)
p.add_argument("--eq", default="non_equalized", choices=["non_equalized", "equalized"])
a, rest = p.parse_known_args()
rest = [r for r in rest if r != "--"]

sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
os.chdir(a.workdir)
sys.argv = ["main.py"] + rest
import main  # noqa: E402  (the author's main.py; nothing runs at import except definitions)

FS, STEP = 25e6, 0.05
GRID = np.arange(-60, 60, STEP)


def to_c(x):
    return x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :]


def cfo_fine(z, P=100):
    s = z[:, :160]
    c = np.angle((s[:, 20:] * np.conj(s[:, :-20])).sum(1)) / (2 * np.pi * 20) * FS / 1e3
    ph = np.angle((z[:, P:200] * np.conj(z[:, :200 - P])).sum(1))
    k = np.round((2 * np.pi * P * c * 1e3 / FS - ph) / (2 * np.pi))
    return (ph + 2 * np.pi * k) / (2 * np.pi * P) * FS / 1e3


def density(f, bw=0.3):
    f = f[np.abs(f) < 60]
    h = np.histogram(f, bins=np.append(GRID, GRID[-1] + STEP))[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-60, 61) * STEP / bw) ** 2)
    return np.convolve(h, k / k.sum(), mode="same") / max(len(f), 1)


def align_to(f, ref, span=5.0):
    d, best = density(f), None
    for o in np.arange(-span, span + 1e-3, STEP):
        sc = float((np.roll(d, -int(round(o / STEP))) * ref).sum())
        best = (sc, o) if best is None or sc > best[0] else best
    return float(best[1])


def group(fl, iters=3):
    offs = np.zeros(len(fl))
    for _ in range(iters):
        ref = np.mean([density(f - o) for f, o in zip(fl, offs)], 0)
        offs = np.array([align_to(f, ref) for f in fl])
    return offs, np.mean([density(f - o) for f, o in zip(fl, offs)], 0)


orig = main.load_single_dataset
conf = main.parse_args()
tx_num, rx_num = (10, 32) if conf.dataset_name == "ManyRx" else (6, 12)
rx_train, rx_test = main.split_receivers(rx_num, conf.all_test_round, conf.test_round)
OFFS = {}
if a.align == "align":
    tr_units = [(r, d) for r in rx_train for d in conf.train_date]
    te_units = [(r, d) for r in rx_test for d in (1, 2, 3, 4)]
    F = {u: cfo_fine(to_c(orig(conf.dataset_name, u[0], u[1], tx_num, a.eq)[0])) for u in tr_units + te_units}
    offs, ref = group([F[u] for u in tr_units])
    OFFS.update({u: float(o) for u, o in zip(tr_units, offs)})
    OFFS.update({u: align_to(F[u], ref) for u in te_units})
    print(f"[align_run] training units {len(tr_units)}: offset sd {offs.std():.2f} kHz, range {offs.min():.2f}..{offs.max():.2f}")
    print("[align_run] test units: " + " ".join(f"{r}/{d}:{OFFS[(r, d)]:+.2f}" for r, d in te_units))
json.dump({"align": a.align, "eq": a.eq, "args": rest, "offsets_khz": {f"{r}_{d}": o for (r, d), o in OFFS.items()}},
          open(f"align_info_r{conf.test_round}_s{conf.seed}_{conf.exp}_pre{conf.pre_train}.json", "w"), indent=1)


def hooked(dataset, rx_index, date_index, n_tx, is_eq):
    x, y = orig(dataset, rx_index, date_index, n_tx, a.eq)
    assert a.align == "none" or (rx_index, date_index) in OFFS, (rx_index, date_index)
    o = OFFS.get((rx_index, date_index), 0.0)
    if o:
        n = np.arange(x.shape[2])
        z = to_c(x) * np.exp(-2j * np.pi * o * 1e3 * n / FS)[None]
        x = np.stack([z.real, z.imag], 1).astype(x.dtype)
    return x, y


main.load_single_dataset = hooked
print(f"[align_run] align={a.align} eq={a.eq} workdir={a.workdir} train={rx_train} test={rx_test}", flush=True)
main.main()
