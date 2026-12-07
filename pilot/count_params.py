"""count_params.py (2026-12-07 17:2x; user "参数是多少"). Counts the parameters of the four baselines from their trained weights
(ManySig seed 2023 round 0 files in runs/manysig) and of our small models (built from small_run25.py's classes is not needed:
TinyB = 204,811, + M5 = 218,240 are logged by the runs). No training, no data.
  state_dict files (ASKNet, WaveMLP): parameters = tensors that are not BatchNorm buffers (running_mean, running_var,
  num_batches_tracked); also reports the buffers and the last layer's shape (the classifier grows with the number of classes).
  pickled full models (FAN, IB-RFF; their classes come from the IB-RFF code directory): sum of p.numel() over parameters().
usage: python count_params.py --ib_code <IB-RFF dir> --out <json>
"""
import argparse
import glob
import json
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ib_code", required=True)
ap.add_argument("--runs", default="runs/manysig")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
sys.path.insert(0, a.ib_code)
BUF = ("running_mean", "running_var", "num_batches_tracked")
O = {}
for name, pat in (("ASKNet", "asknet/weights/ManySig_CR_date1_2_round0_seed2023_*.pth"),
                  ("WaveMLP", "wavemlp/weights/ManySig_CR_noeq_tx6_*_round0_seed2023.pth"),
                  ("FAN", "fan/weights/FAN_DSCNN_32_128_2.0_0.0_0_ManySig_*round=0_seed=2023.pth"),
                  ("IB-RFF", "ibrff/weights/FAN_DSCNN_32_128_2.0_0.08_1_ManySig_*round=0_seed=2023.pth")):
    fs = sorted(glob.glob(os.path.join(a.runs, pat)))
    if not fs:
        O[name] = dict(error=f"no file for {pat}")
        continue
    obj = torch.load(fs[0], map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        ps = list(obj.parameters())
        last = [tuple(p.shape) for p in ps][-2:]
        O[name] = dict(file=os.path.basename(fs[0]), kind="module", params=int(sum(p.numel() for p in ps)),
                       buffers=int(sum(b.numel() for b in obj.buffers())), last_shapes=last)
    else:
        sd = obj.get("state_dict", obj.get("model", obj)) if isinstance(obj, dict) else obj
        ten = {k: v for k, v in sd.items() if torch.is_tensor(v)}
        par = {k: v for k, v in ten.items() if not k.endswith(BUF)}
        O[name] = dict(file=os.path.basename(fs[0]), kind="state_dict", params=int(sum(v.numel() for v in par.values())),
                       buffers=int(sum(v.numel() for k, v in ten.items() if k.endswith(BUF))),
                       last_shapes=[(k, tuple(v.shape)) for k, v in list(par.items())[-2:]])
    print(name, O[name], flush=True)
json.dump(O, open(a.out, "w"), indent=1)
print("COUNT_PARAMS_DONE", flush=True)
