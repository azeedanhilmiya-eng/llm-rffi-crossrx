"""Experiment 28 (pre-registered in 千问实验记录.md, 2026-11-24): an author model (ASKNet's WiSig main.py) trained with a
training-time random time-shift augmentation; the authors' files are not modified.
Augmentation (fixed before running, not tuned): every training packet of every batch, with probability --aug_p (0.5),
is shifted by s samples, |s| uniform in [--aug_min, --aug_max] (3..20, the range of experiment 20's random-shift
control), sign + / - with probability 1/2 each:
  s > 0 (simulated LATE window)      : s zeros in front, the last s samples dropped;
  s < 0 (simulated TRUNCATED window) : the first |s| samples dropped, |s| zeros at the end;
then the packet is power-normalised again exactly as the authors' preprocessing (mean I^2 + Q^2 over 256 = 1).
Only the TRAINING batches are changed (main.train_epoch is wrapped); validation, test, checkpoint selection, file
names and every hyper-parameter are the authors'. RNG: np.random.RandomState(seed + 7), independent of the authors'
seeding. Run it inside the work directory, as main.py itself:
  (cd WORKDIR && python aug_run.py --code ASKNET_WISIG_DIR -- --dataset_name ManyRx --exp CRD --test_round 0 ...)
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="the author code directory that holds main.py")
ap.add_argument("--aug_p", type=float, default=0.5)
ap.add_argument("--aug_min", type=int, default=3)
ap.add_argument("--aug_max", type=int, default=20)
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
seed = int(rest[rest.index("--seed") + 1]) if "--seed" in rest else 2023
code = os.path.abspath(a.code)
sys.path.insert(0, code)
sys.argv = [os.path.join(code, "main.py")] + rest
spec = importlib.util.spec_from_file_location("author_main", os.path.join(code, "main.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)   # defines the functions only (__name__ != "__main__")
RNG = np.random.RandomState(seed + 7)
STAT = {"batches": 0, "seen": 0, "aug": 0}
print(f"[aug] p {a.aug_p} |s| {a.aug_min}..{a.aug_max} seed {seed}+7 code {code} argv {rest}", flush=True)


def shift_batch(x):
    x = x.clone()
    n = x.shape[-1]
    pick = np.nonzero(RNG.rand(x.shape[0]) < a.aug_p)[0]
    for i in pick:
        s = int(RNG.randint(a.aug_min, a.aug_max + 1)) * (1 if RNG.rand() < 0.5 else -1)
        y = torch.zeros_like(x[i])
        if s > 0:
            y[:, s:] = x[i, :, :n - s]
        else:
            y[:, :n + s] = x[i, :, -s:]
        x[i] = y / torch.sqrt((y.double() ** 2).sum() / n).to(y.dtype)
    STAT["batches"] += 1
    STAT["seen"] += x.shape[0]
    STAT["aug"] += len(pick)
    return x


class AugLoader:
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for data, target in self.loader:
            yield shift_batch(data), target

    def __len__(self):
        return len(self.loader)


_orig_train_epoch = M.train_epoch


def train_epoch(model, criterion, train_loader, *args, **kw):
    out = _orig_train_epoch(model, criterion, AugLoader(train_loader), *args, **kw)
    if STAT["batches"] and STAT["batches"] <= len(train_loader):   # first epoch only
        print(f"[aug] epoch 1: {STAT['aug']} of {STAT['seen']} training packets shifted", flush=True)
    return out


M.train_epoch = train_epoch
M.main()
