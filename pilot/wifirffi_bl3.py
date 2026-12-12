"""wifirffi_bl3.py = wifirffi_bl2.py (3dfc650d) with one change (experiment 112, 2026-12-10): in the training receiver's split, the packet that the
authors' expressions put into both the validation and the test part (cells with n % 5 == 3, e.g. 458 packets) is dropped
from the test part. Training and validation parts and the other receivers' test parts are unchanged; where there is no
overlap the split is identical. wifirffi_bl2.py's docstring follows.
wifirffi_bl2.py = wifirffi_bl.py (7ad34289) for the over-the-air scenarios (experiment 106, 2026-12-09): --devs (classes in
this order; the models get len(devs) outputs), cells with fewer than 500 packets (the authors' ratios on the packets the
cell has), --extra_data / --extra_md5 (a second scenario tested on all five receivers with the [10 %, 100 %) split; results
"x<r>", probs "x_rx<r>"), --tag_prefix, --data_md5. wifirffi_bl.py's docstring follows.

wifirffi_bl.py (2026-12-09; user "趁这段时间去测一下我们的基线在这个数据集上的表现"; registered in 千问实验记录.md before
running). The four external baselines of our WiSig tables -- FAN (IB-RFF stage 1), IB-RFF (stage 2), WaveMLP, ASKNet -- on
WiFi_RFFI 20240517 under the authors' flat-fading protocol, with the data and split of wifirffi_run6.py (code copied below,
no CFO handling: each baseline is its own method, nothing of ours is added).
Each baseline's model and training routine are its authors' code, imported from --code (main.py), not re-implemented:
  fan      main.choose_backbone("FAN", "DSCNN", 10, --patch_size, 128, 2.0); main.train_and_evaluate(..., alpha 0):
           NLL, Adam lr 1e-3, ReduceLROnPlateau(0.1, 5, min 1e-6), early stop 10 on the validation loss, <= 200 epochs,
           best-validation model (saved whole by the authors' code; also the stage-1 model of ibrff)
  ibrff    stage 2: torch.load(--stage1) (the FAN model of the same train_rx and seed), new Adam, main.train_and_evaluate(...,
           --alpha) (the authors' HSIC bottleneck term)
  wavemlp  main._build_model_from_conf(use_wavelet 1, --wm_levels, learnable, randn, --wm_kernel); main.train_and_evaluate(...)
           with the authors' defaults (Adam 1e-3, ReduceLROnPlateau 0.1 / 5, early stop 10, <= 200 epochs)
  asknet   main.build_model(candidates 8..64, patch 64, embed 128, mlp 2.0); main.train_and_evaluate(...) with the defaults
Hyper-parameters as in our ManyRx baseline runs (FAN / IB-RFF patch 16, WaveMLP levels 5 / kernel 32, ASKNet defaults); the
validation set is the protocol's (20 % of the training receiver), i.e. the same packets our models validate on.
Data: --data first500 npz (x (N, 256, 2), rx, dev, idx); classes dev4-8, dev10-14; per (receiver, device) cell the first 500
packets; the authors' per-cell shuffle random.seed(seed); random.shuffle; training receiver [0, 60 %) train, [60, 80 %)
validation, [80, 100 %) same-receiver test; other receivers [10 %, 100 %) cross-receiver test; windows (2, 256), unit power.
Writes <workdir>/<tag>.json, <workdir>/probs_<tag>.npz, <workdir>/weights/<tag>.pth; nothing is overwritten (asserted).
usage: python wifirffi_bl.py --data NPZ --workdir DIR --model fan|ibrff|wavemlp|asknet --code AUTHOR_DIR --train_rx 1..5
       --seed 0..4 [--alpha A --stage1 FAN.pth] [--split_only]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--workdir", default="")
p.add_argument("--model", required=True, choices=["fan", "ibrff", "wavemlp", "asknet"])
p.add_argument("--code", default="")
p.add_argument("--train_rx", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--alpha", type=float, default=0.0)
p.add_argument("--stage1", default="")
p.add_argument("--patch_size", type=int, default=16)
p.add_argument("--wm_levels", type=int, default=5)
p.add_argument("--wm_kernel", type=int, default=32)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--eval_bs", type=int, default=256)
p.add_argument("--split_only", action="store_true")
p.add_argument("--data_md5", required=True)
p.add_argument("--devs", default="4,5,6,7,8,10,11,12,13,14")
p.add_argument("--extra_data", default="")
p.add_argument("--extra_md5", default="")
p.add_argument("--tag_prefix", default="wrbl")
a = p.parse_args()
assert (a.model == "ibrff") == bool(a.stage1), "--stage1 is needed for ibrff and only for ibrff"
assert a.model == "ibrff" or a.alpha == 0.0, "--alpha is IB-RFF's"
DEVS = [int(v) for v in a.devs.split(",")]
NC = len(DEVS)
RXS = [1, 2, 3, 4, 5]
PER = 500
TAG = f"{a.tag_prefix}_{a.model}_tr{a.train_rx}" + (f"_a{a.alpha:g}" if a.model == "ibrff" else "") + f"_s{a.seed}"
t0 = time.time()


def log(msg):
    print(f"[wifirffi_bl {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


assert a.split_only or a.workdir, "--workdir is needed"
if a.workdir and not a.split_only:
    os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
    jpath = os.path.join(a.workdir, f"{TAG}.json")
    assert not os.path.exists(jpath), f"{jpath} exists: not overwritten"

# ---------------------------------------------------------------- data and the authors' split (as wifirffi_run6.py)
dmd5 = md5(a.data)
assert dmd5 == a.data_md5, f"data md5 {dmd5} != {a.data_md5}: stop"
Z = np.load(a.data)
X_all, RX_all, DEV_all, IDX_all = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
MAIN = (X_all, RX_all, DEV_all, IDX_all)
EXTRA = None
if a.extra_data:
    _emd5 = md5(a.extra_data)
    assert _emd5 == a.extra_md5, f"extra data md5 {_emd5} != {a.extra_md5}: stop"
    _E = np.load(a.extra_data)
    EXTRA = (_E["x"], _E["rx"].astype(int), _E["dev"].astype(int), _E["idx"].astype(int))


def cell(r, d, A=None):
    """the windows of (receiver r, device d) in file order (idx 0..n-1, n <= PER), as (n, 2, 256) float32, unit power"""
    X_, RX_, DEV_, IDX_ = A or MAIN
    sel = np.nonzero((RX_ == r) & (DEV_ == d))[0]
    sel = sel[np.argsort(IDX_[sel], kind="stable")]
    assert 100 <= len(sel) <= PER and np.array_equal(IDX_[sel], np.arange(len(sel))), (r, d, len(sel))
    x = np.transpose(X_[sel], (0, 2, 1)).astype(np.float64)
    x = x / np.sqrt((x ** 2).sum(1, keepdims=True).mean(2, keepdims=True))
    return x.astype(np.float32)


def authors_perm(n, seed):
    """the authors' per-cell shuffle: random.seed(exp_seed); random.shuffle(index)"""
    index = [i for i in range(n)]
    random.seed(seed)
    random.shuffle(index)
    return np.array(index)


def split_train_rx(n, seed):
    """the authors' expressions (train_ratio 0.6, vld_ratio 0.2, test_ratio 0.2)"""
    p_ = authors_perm(n, seed)
    tr = p_[0:round(n * 0.6)]
    va = p_[round(n * 0.6):round(n * 0.6) + round(n * 0.2)]
    te = p_[round(n * 0.6 + n * 0.2):round(n * 0.6 + n * 0.2 + n * 0.2)]
    te = te[~np.isin(te, va)]   # experiment 112 amendment: when n % 5 == 3 the authors' validation and test parts share one packet; it is dropped from the training receiver's own test part (no-op otherwise)
    return tr, va, te


def split_test_rx(n, seed):
    """the authors' expressions (train_ratio_vld 0.1 unused, test_ratio_vld 0.9)"""
    p_ = authors_perm(n, seed)
    return p_[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]


SETS = {"train": [], "val": [], "test": {r: [] for r in RXS}}
for ci, d in enumerate(DEVS):
    for r in RXS:
        x = cell(r, d)
        if r == a.train_rx:
            tr, va, te = split_train_rx(len(x), a.seed)
            assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "split overlap: stop"
            SETS["train"].append((x[tr], np.full(len(tr), ci)))
            SETS["val"].append((x[va], np.full(len(va), ci)))
            SETS["test"][r].append((x[te], np.full(len(te), ci)))
        else:
            te = split_test_rx(len(x), a.seed)
            SETS["test"][r].append((x[te], np.full(len(te), ci)))


def cat(lst):
    return np.concatenate([u for u, _ in lst]), np.concatenate([v for _, v in lst]).astype(np.int64)


x_tr, y_tr = cat(SETS["train"])
x_va, y_va = cat(SETS["val"])
TEST = {r: cat(SETS["test"][r]) for r in RXS}
TESTX = {}
if EXTRA is not None:
    for r in RXS:
        _parts = []
        for ci, d in enumerate(DEVS):
            _x = cell(r, d, EXTRA)
            _te = split_test_rx(len(_x), a.seed)
            _parts.append((_x[_te], np.full(len(_te), ci)))
        TESTX[r] = cat(_parts)
chk = dict(data_md5=dmd5, n_train=len(y_tr), n_val=len(y_va), n_test={str(r): len(TEST[r][1]) for r in RXS},
           per_class_train=np.bincount(y_tr, minlength=NC).tolist(), devs=DEVS,
           n_test_extra={str(r): len(TESTX[r][1]) for r in TESTX}, extra_md5=a.extra_md5 or None,
           perm_head=authors_perm(PER, a.seed)[:5].tolist(), python=sys.version.split()[0],
           unit_power_max_dev=float(np.abs((x_tr.astype(np.float64) ** 2).sum(1).mean(1) - 1).max()))
log(f"split: train {len(y_tr)}, val {len(y_va)}, test " + ", ".join(f"rx{r} {len(TEST[r][1])}" for r in RXS)
    + f"; perm head {chk['perm_head']}; unit-power deviation {chk['unit_power_max_dev']:.2e}")
if a.split_only:
    print(json.dumps(chk))
    sys.exit(0)

# ---------------------------------------------------------------- the authors' model and training routine
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main as amain  # noqa: E402  (the authors' main.py; only definitions run at import)

chk["author_main"] = [amain.__file__, md5(amain.__file__)]
amain.setup_seed(a.seed)
DEV = "cuda"
train_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=a.bs, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)), batch_size=a.bs, shuffle=False)
wpath = os.path.join(a.workdir, "weights", f"{TAG}.pth")
assert not os.path.exists(wpath), f"{wpath} exists: not overwritten"


def build():
    if a.model == "wavemlp":
        conf = SimpleNamespace(use_wavelet=1, wavelet_levels=a.wm_levels, wavelet_learnable=1, wavelet_init="randn",
                               wavelet_kernel_size=a.wm_kernel)
        return amain._build_model_from_conf(conf, tx_num=NC, wavelet_kernel_size=a.wm_kernel)
    if a.model == "asknet":
        conf = SimpleNamespace(candidates=[8, 16, 24, 32, 48, 64], patch_size=64, embed_dim=128, mlp_ratio=2.0)
        return amain.build_model(conf, num_classes=NC)
    return amain.choose_backbone("FAN", "DSCNN", NC, a.patch_size, 128, 2.0)


if a.model in ("fan", "ibrff"):
    import torch.nn as nn  # noqa: E402
    model = build().cuda() if a.model == "fan" else torch.load(a.stage1, map_location="cuda", weights_only=False)
    if a.model == "ibrff":
        chk["stage1"] = [a.stage1, md5(a.stage1)]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    amain.train_and_evaluate(model, nn.NLLLoss().cuda(), train_loader, val_loader, opt, a.epochs, a.alpha, wpath)
    model = torch.load(wpath, map_location="cuda", weights_only=False)
elif a.model == "wavemlp":
    model = build()
    amain.train_and_evaluate(model, train_loader, val_loader, epochs=a.epochs, save_path=wpath, lr=1e-3, weight_decay=0.0,
                             patience_early_stop=10, scheduler_patience=5, min_lr=1e-6, grad_clip=None, device=DEV,
                             wave_lr_mult=1.0)
    model = build()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model = model.cuda()
else:
    model = build()
    amain.train_and_evaluate(model, train_loader, val_loader, epochs=a.epochs, save_path=wpath, lr=1e-3, weight_decay=0.0,
                             patience_early_stop=10, scheduler_patience=5, min_lr=1e-6, grad_clip=None, device=DEV)
    model = build()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model = model.cuda()
model.eval()
chk["params"] = int(sum(q.numel() for q in model.parameters()))


def logits(xb):
    o = model(xb)
    return o[1] if a.model in ("fan", "ibrff") else (o[0] if a.model == "wavemlp" else o)


def predict(x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            out.append(torch.softmax(logits(torch.from_numpy(x[i:i + a.eval_bs]).to(DEV)).float(), 1).cpu().numpy())
    return np.concatenate(out)


pv = predict(x_va)
val_nll = float(-np.log(np.maximum(pv[np.arange(len(y_va)), y_va], 1e-12)).mean())
res, probs = {}, {}
for r in RXS:
    xt, yt = TEST[r]
    pr = predict(xt)
    pred = pr.argmax(1)
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (yt, pred), 1)
    res[str(r)] = dict(kind="same_rx" if r == a.train_rx else "cross_rx", n=int(len(yt)),
                       acc=float(100 * (pred == yt).mean()),
                       per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                       confusion=cm.tolist())
    probs[f"rx{r}"] = pr.astype(np.float16)
    probs[f"y_rx{r}"] = yt.astype(np.int8)
    log(f"test rx{r} ({res[str(r)]['kind']}): {res[str(r)]['acc']:.2f}%")
for r in TESTX:   # experiment 106: the second scenario, every receiver
    xt, yt = TESTX[r]
    pr = predict(xt)
    pred = pr.argmax(1)
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (yt, pred), 1)
    res[f"x{r}"] = dict(kind="extra_same_rx" if r == a.train_rx else "extra_diff_rx", n=int(len(yt)),
                        acc=float(100 * (pred == yt).mean()),
                        per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                        confusion=cm.tolist())
    probs[f"x_rx{r}"] = pr.astype(np.float16)
    probs[f"y_x_rx{r}"] = yt.astype(np.int8)
    _rx = res[f"x{r}"]
    log(f"extra scenario, test rx{r} ({_rx['kind']}): {_rx['acc']:.2f}%")
cross = [res[str(r)]["acc"] for r in RXS if r != a.train_rx]
log(f"mean over the 4 other receivers: {np.mean(cross):.2f}%; validation NLL {val_nll:.4f}")
out = dict(tag=TAG, args=vars(a), protocol="WiFi_RFFI, authors' split (as wifirffi_run7.py: --devs, short cells, --extra_data)",
           devices=DEVS, results=res, mean_cross_rx=float(np.mean(cross)), val_nll=val_nll, val_acc=float(100 * (pv.argmax(1) == y_va).mean()),
           checks=chk, seconds=time.time() - t0, script_md5=md5(os.path.abspath(__file__)))
np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), **probs)
json.dump(out, open(jpath, "w"), indent=1)
log(f"wrote {jpath}")
print("WIFIRFFI_BL_DONE", flush=True)
