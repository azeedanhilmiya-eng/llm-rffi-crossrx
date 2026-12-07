"""Experiment 44 C (pre-registered in 千问实验记录.md, 2026-12-02 14:00; user "写代码"): attention lag profiles of the six
full-attention layers and hidden-state lag similarity of every layer, for any number of time-domain Qwen checkpoints
(qwen_run.py / v4 / v8 / v9 architecture) of one fold. Inference only.
This is mech_p.py (experiment 30, md5 b2395a21) with --p_pre / --p_rand replaced by repeatable --m NAME=WEIGHTS[=JSON],
and without the occlusion and PCA parts. Data, window selection (good = aligned and snr0 >= 10 dB, bad = snr0 < 10 dB,
--n each, mech_common.pick seeds 0 / 1), batching, autocast and the lag statistics are mech_p.py's, line for line.
  JSON (optional): the run's json; its CR accuracy must match this script's CR accuracy within 0.1 points.
  --ref REF.npz (self-check): for every NAME with REF[NAME_attn_good] (experiment 30 stored pre_* / rand_*), the max
    absolute difference of attn_good must be <= 1e-3, otherwise exit 1 WITHOUT writing --out (attn_bad, hid_good,
    hid_bad differences are reported only).
usage: python mech_p3.py --code IB-RFF --qwen Qwen3.5-0.8B --round 0 --m A=W.pt=J.json --m B=W2.pt --out OUT.npz
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--qwen", required=True)
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--m", action="append", required=True, help="NAME=WEIGHTS.pt or NAME=WEIGHTS.pt=RUN.json")
ap.add_argument("--ref", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
MODELS = []
for s in a.m:
    parts = s.split("=")
    assert len(parts) in (2, 3) and parts[0], f"bad --m {s}"
    assert parts[0] not in [m[0] for m in MODELS], f"duplicate name {parts[0]}"
    MODELS.append((parts[0], parts[1], parts[2] if len(parts) == 3 else ""))
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def log(msg):
    print(f"[mech_p3 r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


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
log(f"CR set {len(Y)} packets; good {len(GOOD)} bad {len(BAD)}; models {[m[0] for m in MODELS]}")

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


def json_cr(path):
    try:
        res = list(json.load(open(path))["res"].values())
        assert len(res) == 1
        return float(res[0]["cond"]["CR"]["overall"]["all"])
    except Exception as e:   # a json in another format must not stop the other models
        log(f"WARNING {path}: no CR accuracy read ({type(e).__name__} {e})")
        return None


OUT, INFO = {}, dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs, mech_common=m_mc),
                     full_attention_layers=FULL, n=dict(cr=int(len(Y)), good=int(len(GOOD)), bad=int(len(BAD))), models={})
for name, w, jpath in MODELS:
    ck = torch.load(w, map_location="cpu", weights_only=False)
    m = QwenRFF()
    m.load_state_dict(ck["state"], strict=True)
    m = m.cuda().eval()
    m.lm.config._attn_implementation = "eager"
    log(f"{name}: loaded {w} (epoch {ck.get('epoch')})")
    P = []
    with torch.no_grad():
        for j, xb in batches(np.arange(len(Y))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.lm(inputs_embeds=m.tokens(xb), use_cache=False).last_hidden_state
            P.append(m.head(h.float().mean(1)).argmax(1).cpu().numpy())
        acc = float(100 * (np.concatenate(P) == Y).mean())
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
    jc = json_cr(jpath) if jpath else None
    if jc is not None and abs(acc - jc) > 0.1:   # recorded, not fatal: exp44_eval.py leaves such a model out of C's verdict
        log(f"WARNING {name}: CR accuracy {acc:.4f} vs json {jc:.4f} (difference > 0.1)")
    for key in ("attn_good", "attn_bad", "hid_good", "hid_bad"):
        OUT[f"{name}_{key}"] = A.mean(key)
    pi5, hg = mc.period_index(A.mean("attn_good")), A.mean("hid_good")   # lags 0..10: PI10 has no right neighbour
    INFO["models"][name] = dict(weights=w, json=jpath, epoch=ck.get("epoch"), cr_acc=acc, json_cr=jc,
                                acc_good=100 * float(A.mean("acc_good")), acc_bad=100 * float(A.mean("acc_bad")),
                                pi5_good_max=float(pi5.max()), heads_pi5_gt_1p5=int((pi5 > 1.5).sum()),
                                hid_contrast5_good=[float(v) for v in hg[:, 5] - (hg[:, 4] + hg[:, 6]) / 2])
    log(f"{name}: " + json.dumps({k: v for k, v in INFO["models"][name].items() if k != "hid_contrast5_good"}))
    del m
    torch.cuda.empty_cache()

if a.ref:
    REF = np.load(a.ref)
    INFO["ref"] = dict(path=a.ref, md5=hashlib.md5(open(a.ref, "rb").read()).hexdigest(), diffs={})
    bad = []
    for name, _, _ in MODELS:
        if f"{name}_attn_good" not in REF.files:
            continue
        d = {key: float(np.abs(OUT[f"{name}_{key}"] - REF[f"{name}_{key}"]).max())
             for key in ("attn_good", "attn_bad", "hid_good", "hid_bad") if f"{name}_{key}" in REF.files}
        INFO["ref"]["diffs"][name] = d
        log(f"ref {name}: max |diff| {d}")
        if not d.get("attn_good", 1.0) <= 1e-3:
            bad.append(name)
    if not INFO["ref"]["diffs"] or bad:
        log(f"FAIL self-check against {a.ref}: compared {list(INFO['ref']['diffs'])}, failed {bad}; nothing written")
        sys.exit(1)
    log("self-check passed")
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), y=Y.astype(np.int8), unit=UNIT.astype(np.int16), snr0=S0.astype(np.float32),
                    cls=CLS.astype(np.int8), **OUT)
log(f"-> {a.out}")
log("DONE")
