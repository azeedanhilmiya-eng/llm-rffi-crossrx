"""Experiment 42 A0 (registered 2026-12-01 in 千问实验记录.md before this code existed; user: "不要丢掉我们的帧检测模块。
你按照你自己的想法先做吧"): weight interpolation (WiSE-FT, Wortsman et al., CVPR 2022) of a fine-tuned time-domain reader
P-aug back towards its initial decoder weights. Inference only.

For every a in --alphas: decoder weights theta_a = (1 - a) * theta_init + a * theta_finetuned (every floating tensor of
model.lm except the unused 1-row embedding); patch embedding, gain and head are the fine-tuned ones. theta_init is
  --init_kind pretrained : the Qwen3.5 checkpoint (as fresh_ext2.py loads it, float32);
  --init_kind shuffled   : the same checkpoint with the elements of every language-model parameter tensor permuted
                           exactly as qwen_run_v4.py --init shuffled did (RandomState(seed + 11), named_parameters order,
                           embed_tokens skipped), i.e. the starting point of experiment 35 E5.
Sets and their order are fresh_ext2.py's seen_same / seen_d34 / CR / CRD (copied line for line; CRf / CRDf are not
computed), so the outputs combine packet by packet with the B files in exp38_eval.full().
Checks (stop before writing anything else if one fails):
  (1) a = 1.0 is run first and must equal the existing per-packet file --ref_npz of the same checkpoint: argmax
      agreement >= 99.9 % on every set and accuracy within --tol_pkts packets;
  (2) the relative distance ||theta_finetuned - theta_init|| / ||theta_init|| (median over tensors) must be < 1.0,
      otherwise theta_init is not the run's starting point (registered check of B1) -> stop.
Outputs: <out_prefix>_a<a>.npz per a (keys as fresh_ext2.py: <set>_logits/_y/_unit/_k) and <out_prefix>.json with the
validation NLL / accuracy and set accuracies of every a, the selected a* (lowest seen_same NLL, ties -> larger a) and the
checks. Nothing is overwritten.
usage (in R, PYTHONPATH=$R/baselines/_shims): python wise_p.py --code IBRFF_DIR --round r --seed s --qwen MODEL_DIR
          --p CKPT --init_kind {pretrained,shuffled} --ref_npz FRESH.npz --out_prefix OUT [--alphas 0.5,0.6,...,1.0]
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
p.add_argument("--p", required=True, help="qwen_run checkpoint (full fine-tuning)")
p.add_argument("--qwen", required=True, help="Qwen3.5-0.8B model directory")
p.add_argument("--init_kind", required=True, choices=["pretrained", "shuffled"])
p.add_argument("--ref_npz", required=True, help="existing fresh_ext2.py output of the same checkpoint (check 1)")
p.add_argument("--out_prefix", required=True)
p.add_argument("--alphas", default="1.0,0.95,0.9,0.8,0.7,0.6,0.5")
p.add_argument("--tol_pkts", type=int, default=3)
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx"])
p.add_argument("--bs", type=int, default=256)
a = p.parse_args()
ALPHAS = [float(x) for x in a.alphas.split(",")]
assert ALPHAS[0] == 1.0, "a = 1.0 must come first (check 1)"
if os.path.exists(a.out_prefix + ".json"):
    sys.exit(f"{a.out_prefix}.json exists: not overwritten")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402
import diag_fan_errors as dfe  # noqa: E402
import importlib.util  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from utils.load_data import load_single_dataset  # noqa: E402

_FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fresh_data2.py")
_spec = importlib.util.spec_from_file_location("fresh_data2", _FD)
fdat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fdat)
TX, RX = 10, 32
t0 = time.time()


def log(msg):
    print(f"[wise_p r{a.round} s{a.seed} {a.init_kind} {time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- sets: fresh_ext2.py, line for line (no fresh sets)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
y_va = y_va.astype(np.int64)
del x_tr, y_tr
_tr_units = [(r, d) for r in rx_train for d in (1, 2)]
_Ut = {u: load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in _tr_units}
_uid = np.concatenate([np.full(len(_Ut[u][1]), u[0] * 10 + u[1]) for u in _tr_units])
_, _vidx = train_test_split(np.arange(len(_uid)), test_size=0.3, random_state=a.seed)
assert np.array_equal(np.concatenate([_Ut[u][1] for u in _tr_units])[_vidx].astype(np.int64), y_va), \
    "validation split differs from main.prepare_dataset"
del _Ut
SETS = {"seen_same": (x_va, y_va, _uid[_vidx], None)}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    U = {u: load_single_dataset(a.dataset, u[0], u[1], TX, "non_equalized") for u in us}
    yy = np.concatenate([U[u][1] for u in us]).astype(np.int64)
    uu = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
    SETS[c] = (np.concatenate([U[u][0] for u in us]), yy, uu, fdat.cell_index(uu, yy))
    del U
log("sets " + ", ".join(f"{c} {len(v[1])}" for c, v in SETS.items()))


# ---------------------------------------------------------------- model: fresh_ext2.py's class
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


class QwenRFF(nn.Module):
    def __init__(self, qwen_dir, shuffle_seed=None, n_cls=TX, patch=16, stride=8, dr=0.1):
        super().__init__()
        from transformers import AutoModel
        full = AutoModel.from_pretrained(qwen_dir, dtype=torch.float32)
        lm = find_text_model(full)
        if shuffle_seed is not None:   # qwen_run_v4.py --init shuffled, line for line
            _rs = np.random.RandomState(shuffle_seed)
            with torch.no_grad():
                for _name, _q in lm.named_parameters():
                    if _name.startswith("embed_tokens"):
                        continue
                    _flat = _q.detach().reshape(-1)
                    _q.copy_(_flat[torch.from_numpy(_rs.permutation(_flat.numel()))].reshape(_q.shape))
        emb = lm.get_input_embeddings()
        H = emb.weight.shape[1]
        rms = float(emb.weight.detach().float().pow(2).mean().sqrt())
        lm.set_input_embeddings(nn.Embedding(1, H))
        self.lm = lm.to(torch.float32)
        del full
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


def run(m, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(xb)[1]
            out.append(o.float().cpu().numpy())
    return np.concatenate(out)


model = QwenRFF(a.qwen, shuffle_seed=(a.seed + 11) if a.init_kind == "shuffled" else None)
init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()
           if k.startswith("lm.") and k != "lm.embed_tokens.weight" and v.is_floating_point()}
ck = torch.load(a.p, map_location="cpu", weights_only=False)
assert not ck["args"].get("lora") and not ck["args"].get("freeze", "none") != "none", "full fine-tuning checkpoints only"
ft = ck["state"]
assert set(init_sd) <= set(ft), "checkpoint lacks decoder tensors"
rel = []
for k, v in init_sd.items():
    n0 = float(v.norm())
    if n0 > 1e-8:
        rel.append(float((ft[k].float() - v).norm()) / n0)
med_rel = float(np.median(rel))
INFO = dict(p=a.p, init_kind=a.init_kind, ref_npz=a.ref_npz, alphas=ALPHAS, ckpt_epoch=ck.get("epoch"),
            checks=dict(median_rel_change=med_rel, n_tensors=len(rel)), per_alpha={})
log(f"loaded {a.p} (epoch {ck.get('epoch')}); {len(init_sd)} decoder tensors interpolated; median relative change "
    f"finetuned vs init {med_rel:.4f}")
assert med_rel < 1.0, "theta_init is not the run's starting point (median relative change >= 1): stop"
model = model.cuda().eval()
ref = np.load(a.ref_npz)
for al in ALPHAS:
    sd = dict(ft)
    for k, v in init_sd.items():
        sd[k] = (1.0 - al) * v + al * ft[k].float()
    model.load_state_dict(sd, strict=True)
    model.eval()
    OUT, row = {}, {}
    for c, (x, y, u, k) in SETS.items():
        lg = run(model, x)
        acc = float(100 * (lg.argmax(1) == y).mean())
        row[c] = acc
        if c == "seen_same":
            row["val_nll"] = float(F.cross_entropy(torch.from_numpy(lg), torch.from_numpy(y)).item())
        if al == 1.0:   # check 1
            assert np.array_equal(ref[f"{c}_y"].astype(np.int64), y) and np.array_equal(ref[f"{c}_unit"], u.astype(np.int16)), \
                f"{c}: set order differs from {a.ref_npz}"
            agree = float((lg.argmax(1) == ref[f"{c}_logits"].argmax(1)).mean())
            racc = float(100 * (ref[f"{c}_logits"].argmax(1) == y).mean())
            INFO["checks"][c] = dict(argmax_agreement=agree, acc=acc, ref_acc=racc)
            log(f"check a=1 {c}: agreement {agree:.5f}, acc {acc:.3f} vs ref {racc:.3f}")
            assert agree >= 0.999 and abs(acc - racc) <= 100 * a.tol_pkts / len(y) + 1e-9, f"{c}: a = 1 differs from ref"
        OUT.update({f"{c}_logits": lg.astype(np.float32), f"{c}_y": y.astype(np.int8), f"{c}_unit": u.astype(np.int16),
                    f"{c}_k": (k if k is not None else np.full(len(y), -1)).astype(np.int16)})
    f = f"{a.out_prefix}_a{al:g}.npz"
    assert not os.path.exists(f), f"{f} exists"
    np.savez_compressed(f, **OUT)
    INFO["per_alpha"][f"{al:g}"] = row
    log(f"a={al:g}: val nll {row['val_nll']:.4f} " + " ".join(f"{c} {row[c]:.2f}" for c in SETS) + f" -> {f}")
best = min(ALPHAS, key=lambda al: (round(INFO["per_alpha"][f"{al:g}"]["val_nll"], 6), -al))
INFO["a_star"] = best
json.dump(INFO, open(a.out_prefix + ".json", "w"), indent=1)
log(f"a* = {best:g}; DONE")
