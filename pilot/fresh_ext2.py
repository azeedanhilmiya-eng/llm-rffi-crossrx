"""P = the method-1 Qwen classifier (qwen_run.py: time-domain IQ, classification head; teacher P of experiment 10) on
the protocol sets seen_same / seen_d34 / CR / CRD and on the FRESH sets CRf / CRDf (packets 101-200 of every (tx, rx,
day) cell of the same test receivers; evaluation only, see fresh_data.py). 2026-11-21, user: "可以用"; pre-check (a) of the routed
dual-read plan (方案设计_11-21). No training.
Checks before writing anything: (1) the logits on the validation split equal the teacher file of experiment 10
(teach_P_r<r>.npz, written by dump_ext.py from the same checkpoint): same labels, argmax agreement >= 99.9 %;
(2) CR / CRD accuracy equals the checkpoint's own json (qwen_run.py's res.cond.<c>.overall.all) within 0.05.
Output npz: <set>_logits (float32, 10 classes), <set>_y, <set>_unit (rx * 10 + day), <set>_k (packet index inside its
cell: 0-99 for seen_d34 / CR / CRD, 100-199 for the fresh sets, -1 for seen_same), in the same order as
qwen_lm_v9.py --stage fresh. fresh_data.py is loaded by absolute path from this script's directory.
fresh_ext2.py (2026-11-22, experiments 18 / 19): fresh_ext.py + --dataset {ManyRx, ManySig} (fresh_data2.py, receiver
tables as qwen_lm_v10.py), --teach_p optional (P models trained after experiment 10 have no teacher file; check 2 then
carries the reproduction check alone) and --tol_pkts: check 2 allows max(0.05 points, tol_pkts packets) (ManySig's
3600-packet sets: one packet = 0.028 points; bf16 batches can move a packet or two).
usage (in R, PYTHONPATH=$R/baselines/_shims): python fresh_ext2.py [--dataset ManySig] [--tol_pkts 3] --code IBRFF_DIR --round r [--seed 2023]
          --p QWEN_RUN_CKPT --qwen MODEL_DIR --teach_p teach_P_r.npz --expect_json P.json --out OUT.npz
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
p.add_argument("--p", required=True, help="qwen_run.py checkpoint (method 1, 0.8B pretrained, full fine-tuning)")
p.add_argument("--qwen", required=True, help="Qwen3.5-0.8B model directory (architecture for --p)")
p.add_argument("--teach_p", default="", help="teach_P_r<r>.npz of experiment 10 (validation logits check; optional)")
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"])
p.add_argument("--tol_pkts", type=int, default=0)
p.add_argument("--expect_json", required=True, help="qwen_run.py json of the --p run (CR / CRD accuracy check)")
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

_FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fresh_data2.py")   # never a copy inside --code
_spec = importlib.util.spec_from_file_location("fresh_data2", _FD)
fdat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fdat)
FD_MD5 = hashlib.md5(open(_FD, "rb").read()).hexdigest()

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # receiver tables of the 12 ManySig receivers, as qwen_lm_v10.py
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
t0 = time.time()


def log(msg):
    print(f"[fresh_ext r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
y_va = y_va.astype(np.int64)
del x_tr, y_tr
log(f"val {x_va.shape}; test rx {rx_test}")
# unit ids of the validation packets, as qwen_lm_v8.py: units of the training receivers, days 1-2, split by the seed
_tr_units = [(r, d) for r in rx_train for d in (1, 2)]
_Ut = {u: load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in _tr_units}
_uid = np.concatenate([np.full(len(_Ut[u][1]), u[0] * 10 + u[1]) for u in _tr_units])
_, _vidx = train_test_split(np.arange(len(_uid)), test_size=0.3, random_state=a.seed)
assert np.array_equal(np.concatenate([_Ut[u][1] for u in _tr_units])[_vidx].astype(np.int64), y_va), \
    "validation split differs from main.prepare_dataset"
del _Ut

SETS = {"seen_same": (x_va, y_va, _uid[_vidx], None)}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]   # as qwen_run.py / qwen_lm_v8.py: units (r, d)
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


def find_text_model(m):   # qwen_run.py / dump_ext.py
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


class QwenRFF(nn.Module):   # qwen_run.py's class as copied in dump_ext.py (full fine-tuning only)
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


def run(m, x):   # dump_ext.py's run(): batches of --bs, bf16 autocast
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(xb)[1]
            out.append(o.float().cpu().numpy())
    return np.concatenate(out)


ck = torch.load(a.p, map_location="cpu", weights_only=False)
assert not ck["args"].get("lora"), "LoRA checkpoint: not supported here"
model = QwenRFF(a.qwen).cuda().eval()
model.load_state_dict(ck["state"], strict=True)
log(f"loaded {a.p} (epoch {ck.get('epoch')})")

INFO = dict(p=a.p, teach_p=a.teach_p, expect_json=a.expect_json, checks={}, sets={},
            modules=dict(fresh_data=[_FD, FD_MD5], diag_fan_errors=os.path.abspath(dfe.__file__)))
lv = run(model, x_va)                                     # check 1: experiment 10's teacher file (if given)
INFO["checks"]["val_acc"] = float(100 * (lv.argmax(1) == y_va).mean())
if a.teach_p:
    z = np.load(a.teach_p, allow_pickle=True)
    assert np.array_equal(z["y_va"].astype(np.int64), y_va), "validation labels differ from the teacher file"
    agree = float((lv.argmax(1) == z["logits_va"].argmax(1)).mean())
    INFO["checks"]["val_argmax_agreement"] = agree
    INFO["checks"]["val_max_abs_logit_diff"] = float(np.abs(lv - z["logits_va"]).max())
    log(f"check val vs {a.teach_p}: argmax agreement {agree:.5f}, max |logit diff| "
        f"{INFO['checks']['val_max_abs_logit_diff']:.4f}, val acc {INFO['checks']['val_acc']:.2f}")
    assert agree >= 0.999, "validation logits differ from the teacher file: wrong checkpoint / input path"
else:
    log(f"no teacher file: check 1 skipped (val acc {INFO['checks']['val_acc']:.2f}); check 2 below")

ref = json.load(open(a.expect_json))["res"][f"r{a.round}_s{a.seed}"]["cond"]
OUT = {}
for c, (x, y, u, k) in SETS.items():
    lg = lv if c == "seen_same" else run(model, x)
    acc = float(100 * (lg.argmax(1) == y).mean())
    INFO["sets"][c] = dict(n=int(len(y)), acc=acc)
    if c in ref:                                            # check 2: the run's own json
        INFO["checks"][c] = dict(acc=acc, json=ref[c]["overall"]["all"])
        log(f"check {c}: acc {acc:.4f} (json {ref[c]['overall']['all']:.4f})")
        tol = max(0.05, 100 * a.tol_pkts / len(y))
        INFO["checks"][c]["tol"] = tol
        assert abs(acc - ref[c]["overall"]["all"]) <= tol, f"{c}: accuracy differs from the json"
    else:
        log(f"{c}: n {len(y)} acc {acc:.2f}")
    OUT.update({f"{c}_logits": lg.astype(np.float32), f"{c}_y": y.astype(np.int8), f"{c}_unit": u.astype(np.int16),
                f"{c}_k": (k if k is not None else np.full(len(y), -1)).astype(np.int16)})
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), **OUT)
log(f"-> {a.out}")
log("DONE")
