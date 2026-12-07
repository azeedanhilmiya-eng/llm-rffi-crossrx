"""fresh_u.py (2026-11-29, experiment 39, user "现在写并接上"): per-window outputs of a qwen_run-type classifier
(qwen_run.py / v5 / v6 checkpoint: patch embedding -> Qwen3.5 decoder -> mean over tokens -> linear head) on the
protocol sets seen_same / seen_d34 / CR / CRD and the fresh sets CRf / CRDf, WITH the frame-structure fields and the
re-synchronised reading that qwen_lm_v12.py --stage fresh writes for the spectral reader B.
= fresh_ext2.py (sets, order, check 2, model class, run(); check 1 = the experiment-10 teacher file is dropped) plus:
  --input {time, freq}: freq = qwen_lm_v12.py's to_freq (centred 256-point FFT / sqrt(256), real and imaginary parts),
      applied to every window right before the model (the unified spectral reader U of experiment 39); time =
      fresh_ext2.py's path exactly. The checkpoint's own args.input (qwen_run_v6.py; absent = time) must agree.
  detection + re-synchronisation exactly as qwen_lm_v12.py --stage fresh, on the time-domain windows of every set:
      snr0 = fresh_data2.snr0, (x', info) = resync_eval.resync(x, T_REF, the authors' preprocessing); the aligned copy
      x' of every shifted window (cls 1) goes through the same input transform and the same model.
  --expect_key: json key of the reference entry for check 2 ("res" = qwen_run's loss-best state, "res_accbest" =
      qwen_run_v6.py's validation-accuracy-best state).
  --check_det B.npz: a qwen_lm_v11 / v12 --stage fresh file of the SAME dataset / seed / fold. For every set:
      y, unit, k, cls, D, Dest, rs_idx must be identical (assert); snr0 is compared too (bit-identical -> recorded,
      otherwise the max |difference| is recorded and must be <= 1e-3 dB; snr0 is not used by the clean reading).
  --same_as F.npz: a fresh_ext2.py file of the same checkpoint: <set>_logits / _y / _unit / _k must be identical
      (self-test 1 of experiment 39, --input time).
Output npz, per set: <set>_logits (float32), <set>_probs (softmax of the logits, float32), <set>_y, <set>_unit
(rx * 10 + day), <set>_k (index inside the (tx, rx, day) cell; -1 for seen_same), <set>_snr0, <set>_cls (0 aligned,
1 shifted, 2 no periodic preamble), <set>_D (applied shift, cls 1 only), <set>_Dest, <set>_rs_idx (indices of the cls-1
windows), <set>_rs_logits / <set>_rs_probs (the model on their re-synchronised copies); info (json: checks, md5 sums).
The field names of B's files are kept, so the clean reading of exp38_eval.py applies to U unchanged.
usage (in R, PYTHONPATH=$R/baselines/_shims): python fresh_u.py --input freq [--dataset ManySig] [--tol_pkts 3]
          --code IBRFF_DIR --round r --seed s --p CKPT --qwen MODEL_DIR --expect_json RUN.json [--expect_key res]
          [--check_det B.npz] [--same_as EXT2.npz] --out OUT.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--round", type=int, required=True)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--p", required=True, help="qwen_run / v5 / v6 checkpoint (0.8B, full fine-tuning)")
p.add_argument("--qwen", required=True, help="Qwen3.5-0.8B model directory (architecture for --p)")
p.add_argument("--input", required=True, choices=["time", "freq"])
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"])
p.add_argument("--tol_pkts", type=int, default=0)
p.add_argument("--expect_json", required=True, help="json of the --p run (CR / CRD accuracy check)")
p.add_argument("--expect_key", default="res", choices=["res", "res_accbest"])
p.add_argument("--check_det", default="", help="B's qwen_lm_v12 --stage fresh file of the same dataset / seed / fold")
p.add_argument("--same_as", default="", help="fresh_ext2.py file of the same checkpoint (self-test 1)")
p.add_argument("--out", required=True)
p.add_argument("--bs", type=int, default=256)
a = p.parse_args()
if os.path.exists(a.out):
    sys.exit(f"{a.out} exists: not overwritten")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402
from utils.load_data import preprocessing as authors_pre  # noqa: E402


def load_here(name):   # by absolute path from this script's directory: never a same-named copy inside --code
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


fdat, _m1 = load_here("fresh_data2")
rse, _m2 = load_here("resync_eval")

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # receiver tables of the 12 ManySig receivers, as qwen_lm_v10.py / fresh_ext2.py
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
t0 = time.time()


def log(msg):
    print(f"[fresh_u {a.input} r{a.round} s{a.seed} {time.time() - t0:6.0f}s] {msg}", flush=True)


def to_freq(x):   # qwen_lm_v12.py's to_freq, verbatim
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / np.sqrt(z.shape[1])
    return np.stack([Z.real, Z.imag], 1).astype(np.float32)


def IN(x):   # the model's input transform
    return to_freq(x) if a.input == "freq" else x


# ---------------------------------------------------------------- sets (fresh_ext2.py, unchanged)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
y_va = y_va.astype(np.int64)
del x_tr, y_tr
log(f"val {x_va.shape}; test rx {rx_test}")
_tr_units = [(r, d) for r in rx_train for d in (1, 2)]
_Ut = {u: load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in _tr_units}
_uid = np.concatenate([np.full(len(_Ut[u][1]), u[0] * 10 + u[1]) for u in _tr_units])
_, _vidx = train_test_split(np.arange(len(_uid)), test_size=0.3, random_state=a.seed)
assert np.array_equal(np.concatenate([_Ut[u][1] for u in _tr_units])[_vidx].astype(np.int64), y_va), \
    "validation split differs from main.prepare_dataset"
# qwen_lm_v12.py builds its seen_same windows from these units (xt[vidx]); fresh_ext2.py uses x_va. Record whether
# they are the same bits (the detector fields of B's file were computed on xt[vidx]).
VA_BITS = bool(np.array_equal(np.concatenate([_Ut[u][0] for u in _tr_units])[_vidx], x_va))
log(f"seen_same: x_va bit-identical to the units' xt[vidx]: {VA_BITS}")
del _Ut

SETS = {"seen_same": (x_va, y_va, _uid[_vidx], None)}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    U = {u: load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in us}
    yy = np.concatenate([U[u][1] for u in us]).astype(np.int64)
    uu = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
    SETS[c] = (np.concatenate([U[u][0] for u in us]), yy, uu, fdat.cell_index(uu, yy))
    del U
for c, days in (("CRf", (1, 2)), ("CRDf", (3, 4))):
    parts = [(fdat.load_unit(r, d, 100, 200, TX, a.dataset), r * 10 + d) for r in rx_test for d in days]
    SETS[c] = (np.concatenate([q[0][0] for q in parts]), np.concatenate([q[0][1] for q in parts]).astype(np.int64),
               np.concatenate([np.full(len(q[0][1]), q[1]) for q in parts]), np.concatenate([q[0][2] for q in parts]))
log("sets " + ", ".join(f"{c} {len(v[1])}" for c, v in SETS.items()))
_nf = 0.75 * len(rx_test) * 2 * TX * 100
assert len(SETS["CRf"][1]) > _nf and len(SETS["CRDf"][1]) > _nf, "fewer fresh packets than expected"


# ---------------------------------------------------------------- model (fresh_ext2.py, unchanged)
def find_text_model(m):
    for name in ("language_model", "model.language_model", "model"):
        cur = m
        try:
            for part in name.split("."):
                cur = getattr(cur, part)
        except AttributeError:
            continue
        if hasattr(cur, "layers") and hasattr(cur, "norm"):
            return cur
    if hasattr(m, "layers") and hasattr(m, "norm"):
        return m
    raise RuntimeError("cannot find the text decoder in " + type(m).__name__)


class QwenRFF(nn.Module):   # qwen_run.py's class as copied in dump_ext.py / fresh_ext2.py (full fine-tuning only)
    def __init__(self, qwen_dir, n_cls=TX, patch=16, stride=8, dr=0.1):
        super().__init__()
        from transformers import AutoModel
        full = AutoModel.from_pretrained(qwen_dir, dtype=torch.float32)
        lm = find_text_model(full)
        emb = lm.get_input_embeddings()
        H = emb.weight.shape[1]
        rms = float(emb.weight.detach().float().pow(2).mean().sqrt())
        lm.set_input_embeddings(nn.Embedding(1, H))
        self.lm = lm.to(torch.float32)
        del full
        self.n_lora = 0
        self.H, self.emb_rms = H, rms
        self.patch = nn.Conv1d(2, H, kernel_size=patch, stride=stride)
        self.in_norm = nn.LayerNorm(H, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(rms))
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(H, n_cls)

    def forward(self, x):
        t = self.patch(x).transpose(1, 2)
        t = self.in_norm(t) * self.gain
        h = self.lm(inputs_embeds=t, use_cache=False).last_hidden_state
        f = h.float().mean(1)
        return f, self.head(self.drop(f))


def run(m, x):   # fresh_ext2.py's run(): batches of --bs, bf16 autocast; x already transformed by IN
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(xb)[1]
            out.append(o.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, TX), np.float32)


def softmax(lg):
    z = lg.astype(np.float64)
    z = np.exp(z - z.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True)).astype(np.float32)


ck = torch.load(a.p, map_location="cpu", weights_only=False)
assert not ck["args"].get("lora"), "LoRA checkpoint: not supported here"
assert ck["args"].get("input", "time") == a.input, f"checkpoint trained with input {ck['args'].get('input', 'time')}"
assert ck["args"].get("dataset", "ManyRx") == a.dataset and ck["args"]["seed"] == a.seed and ck["args"]["round"] == a.round, \
    "checkpoint is from another dataset / seed / fold"
model = QwenRFF(a.qwen).cuda().eval()
model.load_state_dict(ck["state"], strict=True)
log(f"loaded {a.p} (epoch {ck.get('epoch')}, select {ck.get('select', 'val_loss')})")

INFO = dict(p=a.p, input=a.input, expect_json=a.expect_json, expect_key=a.expect_key, check_det=a.check_det,
            same_as=a.same_as, T=rse.T_REF, epoch=ck.get("epoch"), checks=dict(va_bits=VA_BITS), sets={},
            resync_rule=dict(thr=rse.THR, min_run=rse.MIN_RUN, tol=rse.TOL, agree=rse.AGREE),
            modules=dict(fresh_data=_m1, resync_eval=_m2, diag_fan_errors=os.path.abspath(dfe.__file__)))
ref = json.load(open(a.expect_json))[a.expect_key][f"r{a.round}_s{a.seed}"]["cond"]
BD = np.load(a.check_det) if a.check_det else None
SA = np.load(a.same_as) if a.same_as else None
OUT = {}
for c, (x, y, u, k) in SETS.items():
    k = (k if k is not None else np.full(len(y), -1)).astype(np.int16)
    lg = run(model, IN(x))
    acc = float(100 * (lg.argmax(1) == y).mean())
    if c in ref:                                            # check 2: the run's own json
        tol = max(0.05, 100 * a.tol_pkts / len(y))
        INFO["checks"][c] = dict(acc=acc, json=ref[c]["overall"]["all"], tol=tol)
        log(f"check {c}: acc {acc:.4f} (json {ref[c]['overall']['all']:.4f}, tol {tol:.3f})")
        assert abs(acc - ref[c]["overall"]["all"]) <= tol, f"{c}: accuracy differs from the json"
    s0 = fdat.snr0(x)                                       # detection + re-synchronisation, as qwen_lm_v12 --stage fresh
    xr, info = rse.resync(x, rse.T_REF, authors_pre)
    ch = np.nonzero(info["cls"] == 1)[0]
    keep = info["cls"] != 1
    assert np.array_equal(xr[keep], x[keep]), f"{c}: unchanged windows differ after resync"
    lr = run(model, IN(xr[ch]))
    okp = lg.argmax(1) == y
    INFO["sets"][c] = dict(n=int(len(y)), acc=acc, cls=np.bincount(info["cls"], minlength=3).tolist(),
                           acc_shifted=float(100 * okp[ch].mean()) if len(ch) else None,
                           acc_shifted_resync=float(100 * (lr.argmax(1) == y[ch]).mean()) if len(ch) else None)
    log(f"{c}: " + json.dumps(INFO["sets"][c]))
    rec = {f"{c}_logits": lg.astype(np.float32), f"{c}_probs": softmax(lg), f"{c}_y": y.astype(np.int8),
           f"{c}_unit": u.astype(np.int16), f"{c}_k": k, f"{c}_snr0": s0.astype(np.float32),
           f"{c}_cls": info["cls"].astype(np.int8), f"{c}_D": info["D"].astype(np.int16),
           f"{c}_Dest": info["D_est"].astype(np.int16), f"{c}_rs_idx": ch.astype(np.int32),
           f"{c}_rs_logits": lr.astype(np.float32), f"{c}_rs_probs": softmax(lr)}
    if BD is not None:                                      # detector fields = B's file (registered self-test 2)
        for f_ in ("y", "unit", "k", "cls", "D", "Dest", "rs_idx"):
            assert np.array_equal(rec[f"{c}_{f_}"], BD[f"{c}_{f_}"]), f"{c}_{f_} differs from {a.check_det}"
        d0 = float(np.abs(rec[f"{c}_snr0"].astype(np.float64) - BD[f"{c}_snr0"]).max())
        same = bool(np.array_equal(rec[f"{c}_snr0"], BD[f"{c}_snr0"]))
        INFO["checks"][f"det_{c}"] = dict(fields_identical=True, snr0_identical=same, snr0_max_abs_diff=d0)
        log(f"check det {c}: y unit k cls D Dest rs_idx identical; snr0 identical {same} (max |diff| {d0:.2e} dB)")
        assert d0 <= 1e-3, f"{c}_snr0 differs from {a.check_det} by {d0} dB"
    if SA is not None:                                      # fresh_ext2.py's output of the same checkpoint (self-test 1)
        for f_ in ("logits", "y", "unit", "k"):
            assert np.array_equal(rec[f"{c}_{f_}"], SA[f"{c}_{f_}"]), f"{c}_{f_} differs from {a.same_as}"
        INFO["checks"][f"same_{c}"] = True
        log(f"check same_as {c}: logits y unit k identical to {a.same_as}")
    OUT.update(rec)
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), **OUT)
log(f"-> {a.out}")
log("DONE")
