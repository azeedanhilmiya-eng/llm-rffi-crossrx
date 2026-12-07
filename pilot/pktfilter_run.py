"""Training-time removal of 'bad packets' for the author's UNMODIFIED IB-RFF main.py (plain FAN, stage 1), 2026-11-10.
A bad packet is one whose 256-sample window has no clean L-STF: its L-STF periodicity SNR is below TH dB (default 10,
the threshold fixed in the 11-10 diagnosis before this run; bad_pkts.py 'snr0'):
  ph    = angle( sum z[40:200] conj(z[20:180]) )          (phase advance over one 20-sample STF period, i.e. the CFO)
  noise = mean |z[40:200] - e^{j ph} z[20:180]|^2 / 2      (what does not repeat after one period)
  snr0  = 10 log10( (mean |z[20:200]|^2 - noise) / noise )
It uses only the packet itself: no labels, no model. Only the TRAINING receivers' packets are filtered (this removes
them from both the training and the 30 % validation split that main.py draws from them); the test receivers' packets
are never touched, so CR / CRD are measured on exactly the same test packets as the plain run.
The hook replaces main.load_single_dataset (main.prepare_dataset calls it by name once per (receiver, day)).
Writes WORKDIR/pktfilter_info_r<round>_s<seed>_<exp>.json with the kept / dropped counts per training unit and per tx.
usage: python pktfilter_run.py --code DIR --workdir DIR [--th 10] -- MAIN_ARGS
"""
import argparse
import json
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--th", type=float, default=10.0, help="drop training packets with L-STF periodicity SNR below this (dB)")
a, rest = p.parse_known_args()
rest = [r for r in rest if r != "--"]

sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
os.chdir(a.workdir)
sys.argv = ["main.py"] + rest
import main  # noqa: E402  (the author's main.py; nothing runs at import except definitions)


def stf_snr(x):
    assert x.ndim == 3 and x.shape[1] == 2 and x.shape[2] >= 200, x.shape
    z = x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :].astype(np.float64)
    ph = np.angle((z[:, 40:200] * np.conj(z[:, 20:180])).sum(1))
    r = z[:, 40:200] - np.exp(1j * ph)[:, None] * z[:, 20:180]
    noise = (np.abs(r) ** 2).mean(1) / 2
    pw = (np.abs(z[:, 20:200]) ** 2).mean(1)
    return 10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12))


conf = main.parse_args()
tx_num, rx_num = (10, 32) if conf.dataset_name == "ManyRx" else (6, 12)
rx_train, rx_test = main.split_receivers(rx_num, conf.all_test_round, conf.test_round)
TRAIN = {int(r) for r in rx_train}
assert not TRAIN & {int(r) for r in rx_test}
orig = main.load_single_dataset
INFO = {}


def hooked(dataset, rx_index, date_index, n_tx, is_eq):
    x, y = orig(dataset, rx_index, date_index, n_tx, is_eq)
    if int(rx_index) not in TRAIN:
        return x, y
    keep = stf_snr(x) >= a.th
    INFO[f"{int(rx_index)}_{int(date_index)}"] = {
        "n": int(len(y)), "dropped": int((~keep).sum()),
        "dropped_per_tx": np.bincount(y[~keep].astype(int), minlength=n_tx).tolist()}
    return x[keep], y[keep]


main.load_single_dataset = hooked
print(f"[pktfilter_run] th={a.th} dB workdir={a.workdir} train={sorted(TRAIN)} test={list(rx_test)}", flush=True)
main.main()
tot = sum(v["n"] for v in INFO.values())
drop = sum(v["dropped"] for v in INFO.values())
per_tx = np.sum([v["dropped_per_tx"] for v in INFO.values()], 0).tolist() if INFO else []
print(f"[pktfilter_run] training packets {tot}, dropped {drop} ({100 * drop / max(tot, 1):.2f} %), per tx {per_tx}", flush=True)
json.dump({"th_db": a.th, "args": rest, "train_rx": sorted(TRAIN), "test_rx": [int(r) for r in rx_test],
           "total": tot, "dropped": drop, "dropped_per_tx": per_tx, "units": INFO},
          open(f"pktfilter_info_r{conf.test_round}_s{conf.seed}_{conf.exp}.json", "w"), indent=1)
