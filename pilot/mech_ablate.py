"""Experiment 31 (pre-registered in 千问实验记录.md, 2026-11-24): ablation of the "period" attention heads of the
pretrained time-domain Qwen classifier P. Inference only.
1. Head selection on TRAINING-receiver data (fold's training receivers, day 1, 400 good windows: resync class 0 and
   L-STF periodicity SNR >= 10 dB, seed 0): PI5 = A(lag 5) / mean(A(lag 4), A(lag 6)) per full-attention head;
   period heads = PI5 > 1.5 (k heads).
2. Ablation: the head's 256 dims of the o_proj INPUT are set to zero (Qwen3.5 attention: heads concatenated in order,
   gated by sigmoid(gate), then o_proj).
3. Conditions on the fold's test set CR (all packets): none, period heads, and 5 draws of k random non-period heads.
Output: <out>.json (accuracies overall / good / bad windows, selected heads).
usage: python mech_ablate.py --code IB-RFF --qwen Qwen3.5-0.8B --round 0 --p PRE.pt --out OUT.json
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
ap.add_argument("--p", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--n_rand", type=int, default=5)
ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def log(msg):
    print(f"[ablate r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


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
TX, PER, RX = 10, 8, 32
rx_test = list(range(PER * a.round, PER * a.round + PER))
rx_train = [r for r in range(RX) if r not in rx_test]


def load(units):
    U = {u: IBLD.load_single_dataset("ManyRx", u[0], u[1], TX, "non_equalized") for u in units}
    return (np.concatenate([U[u][0] for u in units]).astype(np.float32), np.concatenate([U[u][1] for u in units]).astype(np.int64))


XS, YS = load([(r, 1) for r in rx_train])
SEL = mc.pick((rse.estimate(rse.to_complex(XS).astype(np.complex128))["cls"] == 0) & (fdat.snr0(XS) >= 10), a.n, 0)
X, Y = load([(r, d) for r in rx_test for d in (1, 2)])
S0 = fdat.snr0(X)
CLS = rse.estimate(rse.to_complex(X).astype(np.complex128))["cls"]
GOOD, BAD = (CLS == 0) & (S0 >= 10), S0 < 10
log(f"selection windows {len(SEL)} (training receivers, day 1); CR {len(Y)}: good {int(GOOD.sum())} bad {int(BAD.sum())}")

from transformers import AutoConfig, AutoModel  # noqa: E402
CFG = AutoConfig.from_pretrained(a.qwen)
TCFG = getattr(CFG, "text_config", CFG)
FULL = [i for i, t in enumerate(TCFG.layer_types) if t == "full_attention"]
NH, HD = TCFG.num_attention_heads, TCFG.head_dim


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
    raise RuntimeError("cannot find the text decoder")


class QwenRFF(nn.Module):   # as mech_p.py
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


ck = torch.load(a.p, map_location="cpu", weights_only=False)
m = QwenRFF()
m.load_state_dict(ck["state"], strict=True)
m = m.cuda().eval()
m.lm.config._attn_implementation = "eager"
MASK = {l: [] for l in FULL}


def make_hook(l):
    def hook(mod, args):
        if not MASK[l]:
            return None
        x = args[0]
        assert x.shape[-1] == NH * HD, (x.shape, NH, HD)
        x = x.clone().view(*x.shape[:-1], NH, HD)
        x[..., MASK[l], :] = 0
        return (x.view(*x.shape[:-2], NH * HD),) + tuple(args[1:])
    return hook


for l in FULL:
    op = m.lm.layers[l].self_attn.o_proj
    assert op.in_features == NH * HD, (l, op.in_features)
    op.register_forward_pre_hook(make_hook(l))

# ---------------------------------------------------------------- 1. head selection on training-receiver windows
A = mc.Acc()
with torch.no_grad():
    for i in range(0, len(SEL), a.bs):
        j = SEL[i:i + a.bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.lm(inputs_embeds=m.tokens(torch.from_numpy(XS[j]).cuda()), use_cache=False, output_attentions=True)
        atts = [t for t in o.attentions if t is not None]
        assert len(atts) == len(FULL), (len(atts), len(FULL))
        A.add("attn", np.stack([mc.attn_lags(t, 0) for t in atts]), len(j))
PI5 = mc.period_index(A.mean("attn"))   # (6, 8)
PERIOD = [(li, h) for li in range(len(FULL)) for h in range(NH) if PI5[li, h] > 1.5]
OTHER = [(li, h) for li in range(len(FULL)) for h in range(NH) if PI5[li, h] <= 1.5]
k = len(PERIOD)
log(f"period heads (layer, head): {[(FULL[li], h) for li, h in PERIOD]}  k = {k}")


# ---------------------------------------------------------------- 2-3. ablation on the test set CR
def evaluate(heads):
    for l in FULL:
        MASK[l] = []
    for li, h in heads:
        MASK[FULL[li]].append(h)
    P = []
    with torch.no_grad():
        for i in range(0, len(Y), a.bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hh = m.lm(inputs_embeds=m.tokens(torch.from_numpy(X[i:i + a.bs]).cuda()), use_cache=False).last_hidden_state
            P.append(m.head(hh.float().mean(1)).argmax(1).cpu().numpy())
    ok = np.concatenate(P) == Y
    return dict(all=float(100 * ok.mean()), good=float(100 * ok[GOOD].mean()), bad=float(100 * ok[BAD].mean()))


R = {"none": evaluate([]), "period": evaluate(PERIOD)}
for s in range(a.n_rand):
    rs = np.random.RandomState(s)
    pick = [OTHER[i] for i in rs.choice(len(OTHER), k, replace=False)] if k else []
    R[f"random{s}"] = evaluate(pick)
    R[f"random{s}"]["heads"] = [(FULL[li], h) for li, h in pick]
rnd = {key: float(np.mean([R[f"random{s}"][key] for s in range(a.n_rand)])) for key in ("all", "good", "bad")}
OUT = dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs, mech_common=m_mc),
           epoch=ck.get("epoch"), full_attention_layers=FULL, pi5_selection=PI5.tolist(), k=k,
           period_heads=[(FULL[li], h) for li, h in PERIOD], results=R, random_mean=rnd,
           n=dict(selection=int(len(SEL)), cr=int(len(Y)), good=int(GOOD.sum()), bad=int(BAD.sum())))
json.dump(OUT, open(a.out, "w"), indent=1)
log("none " + json.dumps(R["none"]) + "  period " + json.dumps(R["period"]) + "  random mean " + json.dumps(rnd))
log("DONE")
