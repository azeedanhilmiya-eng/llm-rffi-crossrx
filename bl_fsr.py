"""Experiment 17 (fair comparison, 2026-11-22; user: "做完公平对照后去按照这个方法跑ManySig"): per-packet outputs of
the four baselines for the frame-structure reading (FSR). Evaluation only, no training, no change to any checkpoint.
For one baseline checkpoint and one fold it writes, on CR / CRD (protocol test sets) and CRf / CRDf (fresh packets
101-200 of the same test receivers, evaluation only): the softmax output, the output on the re-synchronised copy of
every shifted window (resync_eval.resync, rule unchanged), the L-STF periodicity SNR (fresh_data2.snr0) and the window
class -- the same fields as qwen_lm_v11.py --stage fresh, so fair_report.py applies one reading rule to every model.
Models (one per process; the model's code directory is first on sys.path so that its own backbones/ import):
  fan      IB-RFF stage 1 (pickled full model: torch.load, model(x)[1])          --code IB-RFF
  ibrff    IB-RFF stage 2 (same)                                                 --code IB-RFF
  wavemlp  WaveMLP MyModel (state_dict; built by the authors' _build_model_from_conf; model(x)[0])  --code WaveMLP-RFF
  asknet   ASKNet PatchNet (state_dict; built by the authors' build_model; model(x))                --code ASKNet-RFF/WiSig
Data: the IB-RFF repository's loader (--ib_code/utils/load_data.py, loaded by file path); for wavemlp / asknet the
model's own repository loader must return bit-identical arrays on every test unit (checked, stop otherwise).
Check before writing anything: the accuracy on CR and CRD equals the model's own log ("Test Accuracy: 0.xxxx") within
--tol_pkts packets plus the 4-decimal rounding of the log, else stop. Exception (report only): IB-RFF folds whose CR
and CRD alphas coincide share one file name, so the CRD run overwrote the CR checkpoint (ManyRx fold 1; ManySig folds
2, 3); the CR set then uses the CRD-run model (same training data, seed and alpha) and its CR check is recorded only.
usage (in R, PYTHONPATH=$R/baselines/_shims): env/rffi/bin/python pilot/bl_fsr.py --model M --code DIR --ib_code DIR
        --dataset {ManyRx,ManySig} --round r --w_cr CKPT --w_crd CKPT --log_cr LOG --log_crd LOG --out OUT.npz
        [--wm_levels 5 --wm_kernel 32]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["fan", "ibrff", "wavemlp", "asknet"])
p.add_argument("--code", required=True, help="the model's code directory")
p.add_argument("--ib_code", required=True, help="IB-RFF code directory (data loader)")
p.add_argument("--dataset", required=True, choices=["ManyRx", "ManySig"])
p.add_argument("--round", type=int, required=True)
p.add_argument("--w_cr", required=True)
p.add_argument("--w_crd", required=True)
p.add_argument("--log_cr", required=True)
p.add_argument("--log_crd", required=True)
p.add_argument("--out", required=True)
p.add_argument("--wm_levels", type=int, default=5)
p.add_argument("--wm_kernel", type=int, default=32)
p.add_argument("--tol_pkts", type=int, default=3)
p.add_argument("--bs", type=int, default=256)
a = p.parse_args()
if os.path.exists(a.out):
    sys.exit(f"{a.out} exists: not overwritten")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def log(msg):
    print(f"[bl_fsr {a.model} {a.dataset} r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


IBLD, m_ld = load_file("ib_load_data", os.path.join(a.ib_code, "utils", "load_data.py"))
fdat, m_fd = load_file("fresh_data2", os.path.join(HERE, "fresh_data2.py"))
rse, m_rs = load_file("resync_eval", os.path.join(HERE, "resync_eval.py"))
fdat._ld = lambda: IBLD          # fresh_data2 reads the IB-RFF loader (never a same-named module of --code)
sys.path.insert(0, a.code)       # the model's own backbones/ (and, for fan / ibrff, the pickled classes)
TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
PER = RX // 4
rx_test = list(range(PER * a.round, PER * a.round + PER))
torch.manual_seed(0)

# ---------------------------------------------------------------- data (IB-RFF loader), same order as qwen_lm_v11 fresh
SETS = {}
for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    us = [(r, d) for r in rx_test for d in days]
    U = {u: IBLD.load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in us}
    yy = np.concatenate([U[u][1] for u in us]).astype(np.int64)
    uu = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
    SETS[c] = (np.concatenate([U[u][0] for u in us]), yy, uu, fdat.cell_index(uu, yy))
for c, days in (("CRf", (1, 2)), ("CRDf", (3, 4))):
    parts = [(fdat.load_unit(r, d, 100, 200, TX, a.dataset), r * 10 + d) for r in rx_test for d in days]
    SETS[c] = (np.concatenate([q[0][0] for q in parts]), np.concatenate([q[0][1] for q in parts]).astype(np.int64),
               np.concatenate([np.full(len(q[0][1]), q[1]) for q in parts]), np.concatenate([q[0][2] for q in parts]))
nrep = [fdat.check_replica(r, d, TX, a.dataset) for r in rx_test for d in (1, 2, 3, 4)]
log("sets " + ", ".join(f"{c} {len(v[1])}" for c, v in SETS.items()) + f"; replica bit-identical on {len(nrep)} units")
INFO = dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs), checks={}, sets={},
            T=rse.T_REF, flag_db=10.0)

# ---------------------------------------------------------------- model
if a.model in ("wavemlp", "asknet"):
    own, m_own = load_file("own_load_data", os.path.join(a.code, "utils", "load_data.py"))
    INFO["modules"]["own_load_data"] = m_own
    for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):   # the model's own loader gives the same arrays
        for r in rx_test:
            for d in days:
                x0, y0 = IBLD.load_single_dataset(a.dataset, r, d, TX, "non_equalized")
                x1, y1 = own.load_single_dataset(a.dataset, r, d, TX, "non_equalized")
                assert x0.dtype == x1.dtype and np.array_equal(x0, x1) and np.array_equal(y0, y1), \
                    f"{a.model}'s own loader differs from IB-RFF's on unit ({r}, {d}): stop"
    INFO["checks"]["own_loader_identical"] = True
    sys.argv = ["main.py"]
    import main as amain  # noqa: E402  (the authors' main.py of --code; only definitions run at import)
    INFO["modules"]["main"] = [amain.__file__, hashlib.md5(open(amain.__file__, "rb").read()).hexdigest()]


def build():
    if a.model == "wavemlp":
        conf = SimpleNamespace(use_wavelet=1, wavelet_levels=a.wm_levels, wavelet_learnable=1, wavelet_init="randn",
                               wavelet_kernel_size=a.wm_kernel)
        return amain._build_model_from_conf(conf, tx_num=TX, wavelet_kernel_size=a.wm_kernel)
    conf = SimpleNamespace(candidates=[8, 16, 24, 32, 48, 64], patch_size=64, embed_dim=128, mlp_ratio=2.0)
    return amain.build_model(conf, num_classes=TX)


def load_model(path):
    if a.model in ("fan", "ibrff"):
        m = torch.load(path, map_location="cuda", weights_only=False)
    else:
        m = build()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m = m.cuda()
    return m.eval()


def probs(m, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            o = m(torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda())
            o = o[1] if a.model in ("fan", "ibrff") else (o[0] if a.model == "wavemlp" else o)
            out.append(torch.softmax(o.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, TX), np.float32)


def log_acc(path):
    v = re.findall(r"Test Accuracy:\s*([0-9.]+)", open(path, errors="ignore").read())
    assert v, f"no 'Test Accuracy' in {path}"
    return float(v[-1])


same_file = os.path.realpath(a.w_cr) == os.path.realpath(a.w_crd)
overwritten = a.model == "ibrff" and same_file
OUT = {}
models = {}
for c, w, lg in (("CR", a.w_cr, a.log_cr), ("CRD", a.w_crd, a.log_crd), ("CRf", a.w_cr, None), ("CRDf", a.w_crd, None)):
    if w not in models:
        models[w] = load_model(w)
        log(f"loaded {w}")
    m = models[w]
    xc, yc, uc, kc = SETS[c]
    pr = probs(m, xc)
    ok = pr.argmax(1) == yc
    if lg is not None:   # reproduction check against the model's own log
        ref = log_acc(lg)
        diff = abs(int(ok.sum()) - ref * len(yc))
        allowed = a.tol_pkts + 0.00005 * len(yc)
        INFO["checks"][c] = dict(acc=float(100 * ok.mean()), log=100 * ref, diff_pkts=float(diff), allowed=allowed,
                                 log_file=lg, report_only=bool(overwritten and c == "CR"))
        log(f"check {c}: acc {100 * ok.mean():.4f} vs log {100 * ref:.2f} ({diff:.1f} packets, allowed {allowed:.1f})"
            + (" [report only: CR checkpoint overwritten by the CRD run]" if overwritten and c == "CR" else ""))
        if not (overwritten and c == "CR"):
            assert diff <= allowed, f"{c}: accuracy differs from {lg}: wrong checkpoint, model build or data"
    s0 = fdat.snr0(xc)
    xr, info = rse.resync(xc, rse.T_REF, IBLD.preprocessing)
    ch = np.nonzero(info["cls"] == 1)[0]
    keep = info["cls"] != 1
    assert np.array_equal(xr[keep], xc[keep]), f"{c}: unchanged packets differ after resync"
    pr_rs = probs(m, xr[ch])
    fl = s0 < 10.0
    INFO["sets"][c] = dict(n=int(len(yc)), acc=float(100 * ok.mean()), flagged=int(fl.sum()),
                           cls=np.bincount(info["cls"], minlength=3).tolist(),
                           acc_shifted=float(100 * ok[ch].mean()) if len(ch) else None,
                           acc_shifted_resync=float(100 * (pr_rs.argmax(1) == yc[ch]).mean()) if len(ch) else None,
                           weights=w)
    log(f"{c}: " + json.dumps(INFO["sets"][c]))
    OUT.update({f"{c}_probs": pr.astype(np.float32), f"{c}_y": yc.astype(np.int8), f"{c}_unit": uc.astype(np.int16),
                f"{c}_k": kc.astype(np.int16), f"{c}_snr0": s0.astype(np.float32), f"{c}_cls": info["cls"].astype(np.int8),
                f"{c}_D": info["D"].astype(np.int16), f"{c}_Dest": info["D_est"].astype(np.int16),
                f"{c}_rs_idx": ch.astype(np.int32), f"{c}_rs_probs": pr_rs.astype(np.float32)})
INFO["cr_checkpoint_overwritten"] = bool(overwritten)
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), **OUT)
log(f"-> {a.out}")
log("DONE")
