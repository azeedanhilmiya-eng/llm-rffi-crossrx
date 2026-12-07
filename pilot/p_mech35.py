"""Experiment 35 E6-E8 (pre-registered in 千问实验记录.md, 2026-11-26): why the time-domain Qwen classifier P needs
pretraining. Inference only. Per fold, for each checkpoint given with --m NAME=WEIGHTS=JSON (qwen_run.py / v3 / v4):
  check: accuracy on the full test set CR (rx_test, days 1-2) against the run's json (cond CR overall all);
  E7: accuracy on a fixed draw of --n_cr CR packets and --n_seen training-receiver packets (days 1-2) for time-domain
      inputs modified in the frequency domain and transformed back (power re-normalised): none, inband (|k| <= 84 of
      the 256 fftshifted bins), outband (|k| > 84), low32 (|k| <= 32), smoothgain / roughgain (as qwen_lm_v19.py:
      complex gain field, magnitude std 1.5 dB, phase std 1.0 rad; smooth = first 4 DCT basis functions, rough =
      independent per bin);
  E6: cross-entropy and accuracy on the training-receiver packets after adding Gaussian noise to every parameter
      tensor, std = eps * RMS(tensor), eps in --eps, --draws draws each (weights restored after each draw);
  E8: mean-pooled hidden states of the CR draw for the input tokens, each of the layers and the final output
      -> PCA 64 per layer (float16).
Output --out (.npz). Random draws: np.random.RandomState / torch generator seeded per (set, condition) / (eps, draw),
the same for every checkpoint.
usage: python p_mech35.py --code IB-RFF --qwen Qwen3.5-0.8B --round 0 --m P-pre=W.pt=J.json [--m ...] --out OUT.npz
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
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--qwen", required=True)
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--m", action="append", required=True, help="NAME=WEIGHTS=JSON")
ap.add_argument("--out", required=True)
ap.add_argument("--n_cr", type=int, default=4000)
ap.add_argument("--n_seen", type=int, default=3000)
ap.add_argument("--eps", default="0.001,0.003,0.01,0.03")
ap.add_argument("--draws", type=int, default=3)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--no_check", action="store_true", help="smoke test only: skip the full-CR json check")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def log(msg):
    print(f"[p_mech35 r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


IBLD, m_ld = load_file("ib_load_data", os.path.join(a.code, "utils", "load_data.py"))
TX, PER, RX = 10, 8, 32
rx_test = list(range(PER * a.round, PER * a.round + PER))
rx_train = [r for r in range(RX) if r not in rx_test]


def load(units):
    U = {u: IBLD.load_single_dataset("ManyRx", u[0], u[1], TX, "non_equalized") for u in units}
    return (np.concatenate([U[u][0] for u in units]).astype(np.float32), np.concatenate([U[u][1] for u in units]).astype(np.int64),
            np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in units]))


XC, YC, UC = load([(r, d) for r in rx_test for d in (1, 2)])
XS, YS, US = load([(r, d) for r in rx_train for d in (1, 2)])
SEL_C = np.sort(np.random.RandomState(0).permutation(len(YC))[:a.n_cr])
SEL_S = np.sort(np.random.RandomState(1).permutation(len(YS))[:a.n_seen])
NS = XC.shape[-1]
KF = np.rint(np.fft.fftshift(np.fft.fftfreq(NS)) * NS).astype(int)
KI = np.arange(NS)
DCT4 = np.stack([np.cos(np.pi * m * (KI + 0.5) / NS) for m in range(1, 5)])
log(f"CR {len(YC)} packets (draw {len(SEL_C)}); training receivers {len(YS)} packets (draw {len(SEL_S)}); NS {NS}")


def field(rng, n, smooth):
    f = rng.randn(n, 4) @ DCT4 if smooth else rng.randn(n, NS)
    f = f - f.mean(1, keepdims=True)
    return f / f.std(1, keepdims=True)


def tinput(cname, x, rng):
    """time-domain packets (n, 2, NS) -> modified in the fftshifted frequency domain, back to time, power 1"""
    if cname == "none":
        return x
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    if cname == "inband":
        Z = Z * (np.abs(KF) <= 84)
    elif cname == "outband":
        Z = Z * (np.abs(KF) > 84)
    elif cname == "low32":
        Z = Z * (np.abs(KF) <= 32)
    elif cname in ("smoothgain", "roughgain"):
        sm = cname == "smoothgain"
        Z = Z * 10 ** (1.5 * field(rng, len(Z), sm) / 20) * np.exp(1j * 1.0 * field(rng, len(Z), sm))
    else:
        raise ValueError(cname)
    z = np.fft.ifft(np.fft.ifftshift(Z, axes=1), axis=1)
    y = np.stack([z.real, z.imag], 1)
    y = y / np.sqrt((y ** 2).sum((1, 2), keepdims=True) / NS)
    return y.astype(np.float32)


from transformers import AutoConfig, AutoModel  # noqa: E402
CFG = AutoConfig.from_pretrained(a.qwen)
TCFG = getattr(CFG, "text_config", CFG)
LAYER_TYPES = list(TCFG.layer_types)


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


class QwenRFF(nn.Module):   # qwen_run.py's architecture (as mech_p.py), built from the config only
    def __init__(self):
        super().__init__()
        full = AutoModel.from_config(CFG)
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


@torch.no_grad()
def run(m, x, y, hidden=False):
    """accuracy, mean cross-entropy, predictions; with hidden: list of mean-pooled states (input, layers, final)"""
    P, L, H = [], 0.0, None
    for i in range(0, len(y), a.bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs])).cuda()
        yb = torch.from_numpy(y[i:i + a.bs]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.lm(inputs_embeds=m.tokens(xb), use_cache=False, output_hidden_states=hidden)
        f = o.last_hidden_state.float().mean(1)
        lg = m.head(f).float()
        L += float(F.cross_entropy(lg, yb, reduction="sum"))
        P.append(lg.argmax(1).cpu().numpy())
        if hidden:
            hs = [t.float().mean(1).cpu().numpy() for t in o.hidden_states] + [f.cpu().numpy()]
            if H is None:
                H = {k: [] for k in range(len(hs))}
            for k, v in enumerate(hs):
                H[k].append(v)
    P = np.concatenate(P)
    out = (float(100 * (P == y).mean()), L / len(y), P)
    if hidden:
        out = out + ([np.concatenate(H[k]) for k in sorted(H)],)
    return out


def pca64(Fm):
    Fm = Fm.astype(np.float64) - Fm.mean(0)
    U, S, Vt = np.linalg.svd(Fm, full_matrices=False)
    return (Fm @ Vt[:64].T).astype(np.float16), float((S[:64] ** 2).sum() / (S ** 2).sum())


EPS = [float(e) for e in a.eps.split(",")]
COND = ["none", "inband", "outband", "low32", "smoothgain", "roughgain"]
INPUTS = {}
for si, (nm, X_, Y_, SEL) in enumerate((("CR", XC, YC, SEL_C), ("seen", XS, YS, SEL_S))):
    for ki, c in enumerate(COND):
        INPUTS[(nm, c)] = tinput(c, X_[SEL], np.random.RandomState(2000 + 100 * si + ki))
OUT, INFO = {"cr_y": YC[SEL_C].astype(np.int8), "cr_unit": UC[SEL_C].astype(np.int16), "cr_sel": SEL_C.astype(np.int32)}, \
    dict(args=vars(a), modules=dict(ib_load_data=m_ld), layer_types=LAYER_TYPES, models={})
for spec in a.m:
    name, w, js = spec.split("=")
    ck = torch.load(w, map_location="cpu", weights_only=False)
    m = QwenRFF()
    m.load_state_dict(ck["state"], strict=True)
    m = m.cuda().eval()
    I = dict(weights=w, json=js, epoch=ck.get("epoch"))
    if not a.no_check:
        acc_full, _, _ = run(m, XC, YC)
        ref = json.load(open(js))["res"][f"r{a.round}_s2023"]["cond"]["CR"]["overall"]["all"]
        I.update(cr_acc_full=acc_full, cr_acc_json=ref)
        assert abs(acc_full - ref) <= max(0.05, 100 * 3 / len(YC)), f"{name}: CR {acc_full} vs json {ref}: wrong checkpoint"
    I["E7"] = {}
    for (nm, c), xin in INPUTS.items():
        yy = YC[SEL_C] if nm == "CR" else YS[SEL_S]
        acc, ce, pr = run(m, xin, yy)
        I["E7"][f"{nm}|{c}"] = dict(acc=acc, ce=ce)
        if nm == "CR":
            OUT[f"{name}_{c}_pred"] = pr.astype(np.int8)
    base_acc, base_ce, _ = run(m, XS[SEL_S], YS[SEL_S])
    I["E6"] = {"0": [dict(acc=base_acc, ce=base_ce)]}
    params = [q for q in m.parameters() if q.dtype.is_floating_point]
    orig = [q.detach().clone() for q in params]
    for ei, eps in enumerate(EPS):
        I["E6"][str(eps)] = []
        for d in range(a.draws):
            g = torch.Generator(device="cuda").manual_seed(10_000 + 100 * ei + d)
            with torch.no_grad():
                for q in params:
                    q.add_(torch.randn(q.shape, device=q.device, generator=g) * (eps * q.pow(2).mean().sqrt()))
            acc, ce, _ = run(m, XS[SEL_S], YS[SEL_S])
            I["E6"][str(eps)].append(dict(acc=acc, ce=ce))
            with torch.no_grad():
                for q, o in zip(params, orig):
                    q.copy_(o)
    del orig
    acc_h, _, _, Hs = run(m, XC[SEL_C], YC[SEL_C], hidden=True)
    I["E8"] = dict(n_states=len(Hs), acc=acc_h, ev64=[])
    for k, Hk in enumerate(Hs):
        Z, ev = pca64(Hk)
        OUT[f"{name}_h{k:02d}"] = Z
        I["E8"]["ev64"].append(ev)
    INFO["models"][name] = I
    log(f"{name}: check {I.get('cr_acc_full')} (json {I.get('cr_acc_json')}); E7 CR " +
        " ".join(f"{c} {I['E7'][f'CR|{c}']['acc']:.1f}" for c in COND) + "; E6 ce " +
        " ".join(f"{e}:{np.mean([x['ce'] for x in I['E6'][str(e)]]):.3f}" for e in [0] + EPS))
    del m
    torch.cuda.empty_cache()
np.savez_compressed(a.out, info=np.array(json.dumps(INFO)), **OUT)
log(f"-> {a.out}")
log("DONE")
