"""Experiment 30 (pre-registered in 千问实验记录.md, 2026-11-24): penultimate features of an author baseline on the
test set CR of a fold (for the receiver-information probe of mech_probe.py). Model building / loading exactly as
bl_fsr.py; the feature is the INPUT of the model's last nn.Linear with TX outputs (its classifier), captured with a
forward hook; CR accuracy is printed as a check. Output: PCA-64 features + labels (.npz).
usage: python mech_bl.py --model asknet --code ASKNet-RFF/WiSig --ib_code IB-RFF --round 0 --w CR.pth --out OUT.npz
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["fan", "ibrff", "wavemlp", "asknet"])
ap.add_argument("--code", required=True)
ap.add_argument("--ib_code", required=True)
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--w", required=True, help="the CR checkpoint")
ap.add_argument("--out", required=True)
ap.add_argument("--wm_levels", type=int, default=5)
ap.add_argument("--wm_kernel", type=int, default=32)
ap.add_argument("--bs", type=int, default=256)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


IBLD, m_ld = load_file("ib_load_data", os.path.join(a.ib_code, "utils", "load_data.py"))
mc, m_mc = load_file("mech_common", os.path.join(HERE, "mech_common.py"))
sys.path.insert(0, a.code)
TX, PER = 10, 8
rx_test = list(range(PER * a.round, PER * a.round + PER))
us = [(r, d) for r in rx_test for d in (1, 2)]
U = {u: IBLD.load_single_dataset("ManyRx", u[0], u[1], TX, "non_equalized") for u in us}
X = np.concatenate([U[u][0] for u in us]).astype(np.float32)
Y = np.concatenate([U[u][1] for u in us]).astype(np.int64)
UNIT = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
if a.model in ("wavemlp", "asknet"):
    sys.argv = ["main.py"]
    import main as amain  # noqa: E402


def build():
    if a.model == "wavemlp":
        conf = SimpleNamespace(use_wavelet=1, wavelet_levels=a.wm_levels, wavelet_learnable=1, wavelet_init="randn",
                               wavelet_kernel_size=a.wm_kernel)
        return amain._build_model_from_conf(conf, tx_num=TX, wavelet_kernel_size=a.wm_kernel)
    conf = SimpleNamespace(candidates=[8, 16, 24, 32, 48, 64], patch_size=64, embed_dim=128, mlp_ratio=2.0)
    return amain.build_model(conf, num_classes=TX)


if a.model in ("fan", "ibrff"):
    m = torch.load(a.w, map_location="cuda", weights_only=False)
else:
    m = build()
    m.load_state_dict(torch.load(a.w, map_location="cpu"))
    m = m.cuda()
m.eval()
lin = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear) and mod.out_features == TX]
assert lin, "no Linear layer with TX outputs"
CAP = {}
lin[-1].register_forward_hook(lambda mod, inp, out: CAP.update(f=inp[0].detach(), o=out.detach()))
MATCH = []
F, P = [], []
with torch.no_grad():
    for i in range(0, len(Y), a.bs):
        o = m(torch.from_numpy(np.ascontiguousarray(X[i:i + a.bs])).cuda())
        o = o[1] if a.model in ("fan", "ibrff") else (o[0] if a.model == "wavemlp" else o)
        MATCH.append(bool(CAP["o"].shape == o.shape and torch.allclose(CAP["o"].float(), o.float(), atol=1e-3)))
        P.append(o.float().argmax(1).cpu().numpy())
        F.append(CAP["f"].float().reshape(CAP["f"].shape[0], -1).cpu().numpy())
F, P = np.concatenate(F), np.concatenate(P)
Z, ev = mc.pca(F, 64)
INFO = dict(args=vars(a), modules=dict(ib_load_data=m_ld, mech_common=m_mc), cr_acc=float(100 * (P == Y).mean()),
            feat_dim=int(F.shape[1]), n_linear_tx=len(lin), hook_is_classifier=bool(all(MATCH)), pca_ev64=float(ev.sum()))
print(f"[mech_bl {a.model} r{a.round} {time.time() - t0:.0f}s] " + json.dumps(INFO), flush=True)
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), y=Y.astype(np.int8), unit=UNIT.astype(np.int16), feat=Z, ev=ev)
print("DONE", flush=True)
