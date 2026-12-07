"""Experiment 30 (pre-registered in 千问实验记录.md, 2026-11-24): mechanism analyses of the time-domain Qwen
classifier P (qwen_run.py), pretrained vs random-init checkpoints of the same fold. Inference only.
Data: test set CR of the fold (8 test receivers, days 1-2, first 100 packets per cell, IB-RFF loader).
Per checkpoint: CR accuracy (check), mean-pooled features -> PCA 64 (probe), attention lag profiles of the six
full-attention layers on 400 good / 400 bad windows, hidden-state lag similarity of every layer, and accuracy when
40 samples are zeroed at offsets 0..200 (1000 good windows).
usage: python mech_p.py --code IB-RFF --qwen Qwen3.5-0.8B --round 0 --p_pre PRE.pt --p_rand RAND.pt --out OUT.npz
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--qwen", required=True)
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--p_pre", required=True)
ap.add_argument("--p_rand", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--n_occ", type=int, default=1000)
ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def log(msg):
    print(f"[mech_p r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


IBLD, m_ld = load_file("ib_load_data", os.path.join(a.code, "utils", "load_data.py"))
fdat, m_fd = load_file("fresh_data2", os.path.join(HERE, "fresh_data2.py"))
rse, m_rs = load_file("resync_eval", os.path.join(HERE, "resync_eval.py"))
mc, m_mc = load_file("mech_common", os.path.join(HERE, "mech_common.py"))
fdat._ld = lambda: IBLD
TX, PER = 10, 8
rx_test = list(range(PER * a.round, PER * a.round + PER))
us = [(r, d) for r in rx_test for d in (1, 2)]
U = {u: IBLD.load_single_dataset("ManyRx", u[0], u[1], TX, "non_equalized") for u in us}
X = np.concatenate([U[u][0] for u in us]).astype(np.float32)
Y = np.concatenate([U[u][1] for u in us]).astype(np.int64)
UNIT = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
S0 = fdat.snr0(X)
CLS = rse.estimate(rse.to_complex(X).astype(np.complex128))["cls"]
GOOD, BAD = mc.pick((CLS == 0) & (S0 >= 10), a.n, 0), mc.pick(S0 < 10, a.n, 1)
OCC = mc.pick((CLS == 0) & (S0 >= 10), a.n_occ, 2)
log(f"CR set {len(Y)} packets; good {len(GOOD)} bad {len(BAD)} occlusion {len(OCC)}")

from transformers import AutoConfig, AutoModel  # noqa: E402
CFG = AutoConfig.from_pretrained(a.qwen)
TCFG = getattr(CFG, "text_config", CFG)
FULL = [i for i, t in enumerate(TCFG.layer_types) if t == "full_attention"]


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
    raise RuntimeError("cannot find the text decoder")


class QwenRFF(nn.Module):   # qwen_run.py's architecture (fresh_ext2.py copy), built from the config only
    def __init__(self):
        super().__init__()
        full = AutoModel.from_config(CFG, attn_implementation="eager")
        lm = find_text_model(full)
        H = lm.get_input_embeddings().weight.shape[1]
        lm.set_input_embeddings(nn.Embedding(1, H))
        self.lm = lm.to(torch.float32)
        del full
        self.patch = nn.Conv1d(2, H, kernel_size=16, stride=8)
        self.in_norm = nn.LayerNorm(H, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(0.02))
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(H, TX)

    def tokens(self, x):
        return self.in_norm(self.patch(x).transpose(1, 2)) * self.gain


def batches(idx):
    for i in range(0, len(idx), a.bs):
        j = idx[i:i + a.bs]
        yield j, torch.from_numpy(np.ascontiguousarray(X[j])).cuda()


OUT, INFO = {}, dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs, mech_common=m_mc),
                     full_attention_layers=FULL, n=dict(cr=int(len(Y)), good=int(len(GOOD)), bad=int(len(BAD)), occ=int(len(OCC))))
for name, w in (("pre", a.p_pre), ("rand", a.p_rand)):
    ck = torch.load(w, map_location="cpu", weights_only=False)
    m = QwenRFF()
    m.load_state_dict(ck["state"], strict=True)
    m = m.cuda().eval()
    m.lm.config._attn_implementation = "eager"
    log(f"{name}: loaded {w} (epoch {ck.get('epoch')})")
    F, P = [], []
    with torch.no_grad():
        for j, xb in batches(np.arange(len(Y))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.lm(inputs_embeds=m.tokens(xb), use_cache=False).last_hidden_state
            f = h.float().mean(1)
            F.append(f.cpu().numpy())
            P.append(m.head(f).argmax(1).cpu().numpy())
        F, P = np.concatenate(F), np.concatenate(P)
        acc = float(100 * (P == Y).mean())
        Z, ev = mc.pca(F, 64)
        A = mc.Acc()
        for sub, idx in (("good", GOOD), ("bad", BAD)):
            for j, xb in batches(idx):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m.lm(inputs_embeds=m.tokens(xb), use_cache=False, output_attentions=True, output_hidden_states=True)
                atts = [t for t in o.attentions if t is not None] if o.attentions is not None else []
                if len(atts) != len(FULL):
                    raise RuntimeError(f"expected {len(FULL)} attention maps, got {len(atts)} of {len(o.attentions or [])}")
                A.add(f"attn_{sub}", np.stack([mc.attn_lags(t, 0) for t in atts]), len(j))
                A.add(f"hid_{sub}", np.stack([mc.hid_lags(t, 0) for t in o.hidden_states]), len(j))
                A.add(f"acc_{sub}", float((m.head(o.last_hidden_state.float().mean(1)).argmax(1).cpu().numpy() == Y[j]).mean()), len(j))
        occ = {}
        for off in (None,) + mc.OFFSETS:
            ok = 0
            for i in range(0, len(OCC), a.bs):
                j = OCC[i:i + a.bs]
                xb = X[j] if off is None else mc.occlude(X[j], off)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = m.lm(inputs_embeds=m.tokens(torch.from_numpy(np.ascontiguousarray(xb)).cuda()), use_cache=False).last_hidden_state
                ok += int((m.head(h.float().mean(1)).argmax(1).cpu().numpy() == Y[j]).sum())
            occ["none" if off is None else str(off)] = 100 * ok / len(OCC)
    OUT.update({f"{name}_feat": Z, f"{name}_ev": ev, f"{name}_attn_good": A.mean("attn_good"), f"{name}_attn_bad": A.mean("attn_bad"),
                f"{name}_hid_good": A.mean("hid_good"), f"{name}_hid_bad": A.mean("hid_bad")})
    pi5 = mc.period_index(A.mean("attn_good"))
    INFO[name] = dict(weights=w, epoch=ck.get("epoch"), cr_acc=acc, acc_good=100 * float(A.mean("acc_good")),
                      acc_bad=100 * float(A.mean("acc_bad")), occlusion=occ, pi5_good_max=float(pi5.max()),
                      heads_pi5_gt_1p5=int((pi5 > 1.5).sum()), pca_ev64=float(ev.sum()))
    log(f"{name}: " + json.dumps(INFO[name]))
    del m
    torch.cuda.empty_cache()
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), y=Y.astype(np.int8), unit=UNIT.astype(np.int16), snr0=S0.astype(np.float32),
                    cls=CLS.astype(np.int8), **OUT)
log(f"-> {a.out}")
log("DONE")
