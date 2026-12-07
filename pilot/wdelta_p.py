"""Experiment 42 B1 (registered 2026-12-01 in 千问实验记录.md before this code existed): where does full fine-tuning
change the decoder of the time-domain reader P-aug? CPU only, descriptive (no criterion).

For each fold and each initialisation of experiments 33 / 35 E5 (seed 2023, ManyRx, shift augmentation):
  pretrained : theta_init = the Qwen3.5 checkpoint;
  shuffled   : the checkpoint with every language-model tensor permuted as qwen_run_v4.py did (RandomState(seed + 11),
               named_parameters order, embed_tokens skipped);
  random     : regenerated as qwen_run_v3.py did: main.setup_seed(seed), the same split_receivers / prepare_dataset
               calls, then AutoModel.from_config(cfg) (CPU, float32).
per tensor: relative change ||theta_ft - theta_init|| / ||theta_init|| (tensors with ||theta_init|| ~ 0, e.g. norm
weights stored as offsets, get the absolute change instead), aggregated per layer and per component (full attention /
Gated DeltaNet / MLP / norm / other): sqrt(sum ||delta||^2) / sqrt(sum ||theta_init||^2).
Registered reproduction check: if the median relative change of an initialisation is >= 1.0, its theta_init is not the
run's starting point -> reported as "init_not_reproduced" and not interpreted.
usage (in R, PYTHONPATH=$R/baselines/_shims): python wdelta_p.py --code IBRFF_DIR --qwen MODEL_DIR --seed 2023
          --ckpt_pre PATTERN --ckpt_shuf PATTERN --ckpt_rand PATTERN --out OUT.json   (PATTERN contains {r})
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--qwen", required=True)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--ckpt_pre", required=True)
p.add_argument("--ckpt_shuf", required=True)
p.add_argument("--ckpt_rand", required=True)
p.add_argument("--rounds", default="0,1,2,3")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    sys.exit(f"{a.out} exists: not overwritten")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402
from transformers import AutoConfig, AutoModel  # noqa: E402

TX, RX = 10, 32
t0 = time.time()


def log(msg):
    print(f"[wdelta_p {time.time() - t0:6.0f}s] {msg}", flush=True)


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


def lm_state(lm):
    return {"lm." + k: v.detach().float().clone() for k, v in lm.named_parameters() if not k.startswith("embed_tokens")}


def init_pretrained():
    full = AutoModel.from_pretrained(a.qwen, dtype=torch.float32)
    return lm_state(find_text_model(full))


def init_shuffled():
    full = AutoModel.from_pretrained(a.qwen, dtype=torch.float32)
    lm = find_text_model(full)
    rs = np.random.RandomState(a.seed + 11)
    with torch.no_grad():
        for name, q in lm.named_parameters():
            if name.startswith("embed_tokens"):
                continue
            flat = q.detach().reshape(-1)
            q.copy_(flat[torch.from_numpy(rs.permutation(flat.numel()))].reshape(q.shape))
    return lm_state(lm)


def init_random(r):
    main.setup_seed(a.seed)   # qwen_run_v3.py: seed, split, data, then the model
    rx_train, _ = main.split_receivers(RX, 4, r)
    main.prepare_dataset("ManyRx", rx_train, [1, 2], TX, "non_equalized", True, a.seed)
    full = AutoModel.from_config(AutoConfig.from_pretrained(a.qwen))
    return lm_state(find_text_model(full))


def component(name):
    n = name.lower()
    if "norm" in n:
        return "norm"
    if "self_attn" in n:
        return "full_attn"
    if "linear_attn" in n:
        return "deltanet"
    if ".mlp." in n:
        return "mlp"
    return "other"


def layer_of(name):
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def compare(init, ft):
    rel, agg, zero = [], {}, {}
    for k, v in init.items():
        d = float((ft[k].float() - v).norm())
        n0 = float(v.norm())
        key = f"{layer_of(k)}|{component(k)}"
        s = agg.setdefault(key, [0.0, 0.0])
        s[0] += d * d
        s[1] += n0 * n0
        if n0 > 1e-8:
            rel.append(d / n0)
        else:
            zero[k] = d
    out = dict(median_rel=float(np.median(rel)), n_rel=len(rel),
               per_layer_component={k: float(np.sqrt(v[0] / v[1])) if v[1] > 0 else None for k, v in agg.items()},
               abs_change_zero_init=zero)
    out["init_not_reproduced"] = bool(out["median_rel"] >= 1.0)
    return out


RES = {}
PRE = init_pretrained()
log(f"pretrained decoder: {len(PRE)} tensors")
SHUF = init_shuffled()
for r in [int(x) for x in a.rounds.split(",")]:
    for kind, pat in (("pretrained", a.ckpt_pre), ("shuffled", a.ckpt_shuf), ("random", a.ckpt_rand)):
        f = pat.format(r=r)
        ft = torch.load(f, map_location="cpu", weights_only=False)["state"]
        init = PRE if kind == "pretrained" else SHUF if kind == "shuffled" else init_random(r)
        assert set(init) <= set(ft), f"{f}: decoder tensors missing"
        res = compare(init, ft)
        RES[f"r{r}|{kind}"] = dict(ckpt=f, **res)
        log(f"r{r} {kind}: median relative change {res['median_rel']:.4f} over {res['n_rel']} tensors"
            + ("  INIT NOT REPRODUCED" if res["init_not_reproduced"] else ""))
        del ft
json.dump(dict(args=vars(a), res=RES), open(a.out, "w"), indent=1)
log(f"-> {a.out}; DONE")
