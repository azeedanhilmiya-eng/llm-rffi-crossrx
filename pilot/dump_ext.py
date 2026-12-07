"""Teacher logits for qwen_lm_v8.py --kd (2026-11-20, experiment 10, ensemble distillation): the method-1 Qwen
classifier (qwen_run.py, time-domain IQ, classification head) and FAN (the authors' IB-RFF stage 1, NE_none weights)
on the SAME training / validation packets as qwen_lm_v8.py: the authors' main.prepare_dataset with the same seed, so
the order is identical; the labels and a checksum of the raw IQ are stored and checked by the student.
Output per teacher: npz with logits_tr (N, 10) float32, y_tr, xsum, logits_va, y_va, src, kind (same fields as v8's
--stage dump).
usage (in R, PYTHONPATH=$R/baselines/_shims): python dump_ext.py --code IBRFF_DIR --round r [--seed 2023]
          [--p QWEN_RUN_CKPT --qwen MODEL_DIR --p_out P.npz] [--fan FAN_WEIGHTS_DIR --fan_out F.npz]
"""
import argparse
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--round", type=int, required=True)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--p", default="", help="qwen_run.py checkpoint (method 1, 0.8B pretrained, full fine-tuning)")
p.add_argument("--qwen", default="", help="Qwen3.5-0.8B model directory (architecture for --p)")
p.add_argument("--p_out", default="")
p.add_argument("--fan", default="", help="directory with the NE_none FAN weights")
p.add_argument("--fan_out", default="")
p.add_argument("--bs", type=int, default=256)
a = p.parse_args()
assert (a.p and a.qwen and a.p_out) or (a.fan and a.fan_out), "nothing to dump"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402

TX, RX = 10, 32
t0 = time.time()


def log(msg):
    print(f"[dump_ext r{a.round} {time.time() - t0:6.0f}s] {msg}", flush=True)


def xsum(x):   # identical to qwen_lm_v8.py
    x = x.astype(np.float64)
    return np.array([len(x), x.sum(), (x[:, :, ::7] ** 2).sum(), (x[:, 0, :16] * np.arange(1, 17)).sum()])


main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset("ManyRx", rx_train, [1, 2], TX, "non_equalized", True, a.seed)
y_tr, y_va = y_tr.astype(np.int64), y_va.astype(np.int64)
log(f"train {x_tr.shape} val {x_va.shape}")


def run(fn, x, autocast):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda()
            if autocast:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = fn(xb)
            else:
                o = fn(xb)
            out.append(o.float().cpu().numpy())
    return np.concatenate(out)


def save(path, lt, lv, src, kind):
    np.savez(path, logits_tr=lt.astype(np.float32), y_tr=y_tr, xsum=xsum(x_tr), logits_va=lv.astype(np.float32),
             y_va=y_va, src=np.array(src), kind=np.array(kind))
    log(f"{kind} {src} -> {path}: train acc {(lt.argmax(1) == y_tr).mean() * 100:.2f} "
        f"val acc {(lv.argmax(1) == y_va).mean() * 100:.2f}")


# ---------------------------------------------------------------- FAN (authors' full model object, as diag_fan_errors.py)
if a.fan:
    path = os.path.join(a.fan, f"FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={a.round}_seed={a.seed}.pth")
    fan = torch.load(path, map_location="cuda", weights_only=False).eval()
    save(a.fan_out, run(lambda xb: fan(xb)[1], x_tr, False), run(lambda xb: fan(xb)[1], x_va, False), path, "fan")
    del fan
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- method-1 Qwen classifier (classes copied from qwen_run.py)
if a.p:
    A_RUN = SimpleNamespace(grad_ckpt=0)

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

    class QwenRFF(nn.Module):   # qwen_run.py's class, full fine-tuning only (the --p checkpoints have no LoRA)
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

    ck = torch.load(a.p, map_location="cpu", weights_only=False)
    assert not ck["args"].get("lora"), "LoRA checkpoint: not supported here"
    m = QwenRFF(a.qwen).cuda().eval()
    missing, unexpected = m.load_state_dict(ck["state"], strict=True)
    log(f"loaded {a.p} (epoch {ck.get('epoch')})")
    save(a.p_out, run(lambda xb: m(xb)[1], x_tr, True), run(lambda xb: m(xb)[1], x_va, True), a.p, "qwen_cls")
log("DONE")
