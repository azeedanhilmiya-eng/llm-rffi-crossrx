"""shen_lora3.py (2026-12-11, experiment 117; registered in 千问实验记录.md before this script) = shen_lora2.py plus
--eval_from PATH: the saved weights of an experiment-113 run are loaded and NOT trained; the test softmax is saved for
the 9-copy model (as before, p_<rx>) and for ONE pass of the network on copy 0 (p1_<rx>, acc[..]["single_k1"]).
Without --eval_from: shen_lora2.py exactly. shen_lora2.py's docstring follows.

shen_lora2.py (2026-12-10, experiment 113 = experiment 85 restarted + M7; registered in 千问实验记录.md before any code).
= shen_lora.py (fd8fb787, Shen et al.'s receiver-agnostic LoRa RFFI, reproduced step by step) with three changes:
  1. input: the packets are rebuilt from the stored spectra (lora_spec_pack.py: fftshift bins k = -1024..1023, +-125 kHz;
     lora_ring_pack.py: k = -2048..-1025 and 1024..2047), i.e. +-250 kHz, zeros elsewhere, x sqrt(8192), inverse FFT;
  2. --m2: M2, the phase orbit (exp80_modules2.PhaseOrbit): 9 copies, copy 0 unchanged, copies 1..8 the spectrum times a TPh
     all-pass (domain: the central 2048 bins, n = 2048; outside the domain u is clipped; the linear phase that removes the
     energy-weighted mean group delay applies to every bin); |s| uniform integer in [--smin, --smax] = [1, 5]. Training:
     fresh draws per packet and step from the module's own generator (seed + 31); validation and test: 8 fixed draws
     (RandomState(seed + 37), the same for every packet). One AWGN draw per packet, added after the TPh to all 9 copies
     (copy 0 is S0's input). Each copy -> CIS -> the same CNN -> unit 512-d feature; the 9 features are averaged and
     re-normalised -> transmitter head; the receiver (adversarial) head reads the averaged feature; plus the mean over the
     9 copies of the transmitter cross-entropy of tx(copy feature), weight 1 (as M2 on WiSig, --orbit_loss sup). Validation
     loss: the same expression.
  3. the test softmax of every packet of the 20 receivers is saved (probs_<tag>.npz, file order, with the labels) for M7,
     and the json records the training split (seed, n_train, md5 of the shuffle).
Everything else as shen_lora.py: CIS, CNN, receiver-adversarial head (hetero), AWGN SNR U(0, 49) dB on every training and
validation batch, SGD lr 1e-3 momentum 0.9, batch 64, 90/10 split after the shuffle, ReduceLROnPlateau (0.2, patience 10),
EarlyStopping (patience 20), at most 500 epochs, final weights kept, the authors' validation receiver-label bug kept.
Self-checks (stop on failure): 1 rebuild = stored spectrum on the 4096 bins (float64, relative <= 1e-6), zero elsewhere;
2 TPh phase = numpy reference (<= 1e-9 rad), magnitudes unchanged (<= 1e-6); 3 with |s| = 0 the orbit output = one plain
pass (<= 1e-4); 4 CIS (B, 1, 52, 126), finite; 5 saved test labels = stored labels.
usage: python shen_lora2.py --config hetero --seed 0 [--m2] --spec DIR --ring DIR --outdir DIR [--max_epochs E --max_batches B]
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp80_modules2 as E80  # noqa: E402

CONFIGS = {"hetero": ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]}
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
N = 8192
p = argparse.ArgumentParser()
p.add_argument("--config", choices=list(CONFIGS), default="hetero")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--spec", required=True)
p.add_argument("--ring", required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--m2", action="store_true")
p.add_argument("--smin", type=int, default=1)
p.add_argument("--smax", type=int, default=5)
p.add_argument("--copies", type=int, default=8)
p.add_argument("--fix_val_bug", action="store_true")
p.add_argument("--max_epochs", type=int, default=500)
p.add_argument("--max_batches", type=int, default=0, help="smoke test: batches per epoch (0 = all)")
p.add_argument("--mem_frac", type=float, default=0.4)
p.add_argument("--eval_from", default="", help="experiment 117: load these weights, no training, also test one pass (copy 0)")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
os.makedirs(args.outdir, exist_ok=True)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
name = f"{'m2' if args.m2 else 's0'}_{args.config}{'_fixval' if args.fix_val_bug else ''}_s{args.seed}"
assert not os.path.exists(os.path.join(args.outdir, f"{name}.json")), "result exists: not overwritten"
t0 = time.time()
log = lambda msg: print(f"{name} {msg} ({(time.time() - t0) / 60:.1f} min)", flush=True)
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()


def load_spec(stem):
    """-> (n, 4096) complex64 spectrum at signed bins -2048..2047 (ring low | central | ring high), labels"""
    c = np.load(os.path.join(args.spec, stem + ".npy"))
    r = np.load(os.path.join(args.ring, stem + "_ring.npy"))
    assert c.shape[1:] == (2, 2048) and r.shape == c.shape, (stem, c.shape, r.shape)
    z = np.concatenate([r[:, :, :1024], c, r[:, :, 1024:]], 2).astype(np.float32)
    return z[:, 0] + 1j * z[:, 1], np.load(os.path.join(args.spec, stem + "_y.npy")).astype(np.int64)


def rebuild(Z):
    """(..., 4096) spectrum (signed bins -2048..2047) -> (..., 8192) packet: zeros elsewhere, x sqrt(N), inverse FFT"""
    full = torch.zeros(Z.shape[:-1] + (N,), dtype=Z.dtype, device=Z.device)
    full[..., 2048:6144] = Z
    return torch.fft.ifft(torch.fft.ifftshift(full, dim=-1), dim=-1) * math.sqrt(N)


def awgn_noise(x):  # dataset_preparation.awgn with snr_range = range(0, 50): SNR ~ U(0, 49) dB per packet
    snr = torch.rand(x.shape[0], 1, device=x.device) * 49
    n0 = x.abs().pow(2).mean(1, keepdim=True) / 10 ** (snr / 10)
    return torch.sqrt(n0 / 2) * torch.complex(torch.randn_like(x.real), torch.randn_like(x.real))


def cis(x, win=128, crop=0.3):  # ChannelIndSpectrogram.channel_ind_spectrogram: complex [B, 8192] -> [B, 1, 52, 126]
    x = x / x.abs().pow(2).mean(dim=1, keepdim=True).sqrt()
    spec = torch.fft.fftshift(torch.fft.fft(x.unfold(1, win, win // 2), dim=-1) / win, dim=-1) + 1e-12
    spec = spec.transpose(1, 2)
    amp = torch.log10((spec[:, :, 1:] / spec[:, :, :-1]).abs().pow(2))
    return amp[:, math.floor(win * crop):math.ceil(win * (1 - crop)), :].unsqueeze(1)


class ResBlock(nn.Module):
    def __init__(self, cin, c, first=False):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        self.skip = nn.Conv2d(cin, c, 1) if first else nn.Identity()

    def forward(self, x):
        return F.relu(self.skip(x) + self.c2(F.relu(self.c1(x))))


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class Net(nn.Module):  # adv_net of shen_lora.py; feat() is its forward up to the unit feature
    def __init__(self, n_tx, n_rx=0):
        super().__init__()
        self.stem = nn.Conv2d(1, 32, 7, stride=2)
        self.blocks = nn.Sequential(ResBlock(32, 32), ResBlock(32, 32), ResBlock(32, 64, first=True), ResBlock(64, 64))
        self.fc = nn.Linear(64 * 13 * 31, 512)
        self.tx = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, n_tx))
        self.rx = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, n_rx)) if n_rx else None
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def feat(self, s):
        h = self.blocks(F.relu(self.stem(F.pad(s, (2, 3, 2, 3)))))  # Keras 'same' padding for kernel 7, stride 2
        return F.normalize(self.fc(F.avg_pool2d(h, 2).flatten(1)), dim=1)

    def heads(self, f):
        return (self.tx(f), self.rx(GradReverse.apply(f))) if self.rx is not None else (self.tx(f),)

    def forward(self, s):
        return self.heads(self.feat(s))


K_ALL = np.arange(-2048, 2048)
DOM = np.arange(1024, 3072)                     # signed bins -1024..1023: the central 2048 bins
orbit = E80.PhaseOrbit(K_ALL, DOM, 2048, args.smin, args.smax, k_copies=args.copies, seed=args.seed).to(dev) if args.m2 else None


def inputs(Z, fixed, noise=True):
    """Z (B, 4096) complex64 -> list of packets (B, 8192): [x] for S0, [x, copy 1..8] for M2; one noise draw per packet"""
    x = rebuild(Z)
    nz = awgn_noise(x) if noise else None
    if orbit is None:
        return [x + nz if noise else x]
    g, s = orbit.fixed(len(Z), Z.device) if fixed else orbit.sample(len(Z), Z.device)
    ph = orbit.phases(Z.to(torch.complex128), g, s)                       # (B, 8, 4096) float64
    xc = rebuild((Z.to(torch.complex128)[:, None, :] * torch.exp(1j * ph)).to(torch.complex64))
    out = [x] + [xc[:, c] for c in range(xc.shape[1])]
    return [v + nz for v in out] if noise else out


def model_out(model, xs):
    """-> (tx logits of the (averaged) feature, rx logits or None, list of per-copy tx logits or None)"""
    if len(xs) == 1:
        o = model(cis(xs[0]))
        return o[0], (o[1] if len(o) > 1 else None), None
    fs = model.feat(cis(torch.cat(xs, 0))).view(len(xs), len(xs[0]), -1)  # (9, B, 512)
    o = model.heads(F.normalize(fs.mean(0), dim=1))
    return o[0], (o[1] if len(o) > 1 else None), [model.tx(fs[c]) for c in range(len(xs))]


# ---------------------------------------------------------------- data
train_rx = CONFIGS[args.config]
tr = [load_spec(f"{rx}_train") for rx in train_rx]
off = np.cumsum([0] + [len(y) for _, y in tr])
perm = np.random.permutation(off[-1])          # first draw after the seed, as shen_lora.py
Zall = np.concatenate([z for z, _ in tr])[perm]
Y = torch.from_numpy(np.concatenate([y for _, y in tr])[perm]).to(dev)
R = torch.from_numpy(np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(tr)])[perm]).to(dev)
del tr
n_tr = round(0.9 * len(Y))
n_va = len(Y) - n_tr
R_va = R[n_tr:] if args.fix_val_bug else R[:n_tr]  # official: valid generator gets rx_label[:num_train_samples]
adv = len(train_rx) > 1
model = Net(10, len(train_rx) if adv else 0).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
split = dict(seed=args.seed, n_packets=int(len(Y)), n_train=int(n_tr), n_val=int(n_va),
             perm_md5=hashlib.md5(perm.astype(np.int64).tobytes()).hexdigest(), perm_head=perm[:5].tolist())
log(f"train {train_rx}: {n_tr} train / {n_va} val packets, adversarial {adv}, m2 {args.m2}")

# ---------------------------------------------------------------- self-checks
chk = {}
with torch.no_grad():
    c0, _ = load_spec(f"{train_rx[0]}_train")
    Zc = torch.from_numpy(c0[:8].astype(np.complex128)).to(dev)
    xf = rebuild(Zc)
    Fb = torch.fft.fftshift(torch.fft.fft(xf, dim=-1), dim=-1) / math.sqrt(N)
    e1 = float(((Fb[:, 2048:6144] - Zc).abs().max() / Zc.abs().max()).item())
    e1z = float((torch.cat([Fb[:, :2048], Fb[:, 6144:]], 1).abs().max() / Zc.abs().max()).item())
    assert e1 <= 1e-6 and e1z <= 1e-6, ("self-check 1 (rebuild) failed: stop", e1, e1z)
    chk["rebuild"] = dict(max_rel_err=e1, max_rel_outside=e1z)
    Z32 = torch.from_numpy(c0[:4]).to(dev)
    x32 = rebuild(Z32)
    s_ = cis(x32)
    assert tuple(s_.shape) == (4, 1, 52, 126) and bool(torch.isfinite(s_).all()), ("self-check 4 (CIS) failed: stop", tuple(s_.shape))
    chk["cis_shape"] = list(s_.shape)
    if orbit is not None:
        g, s = orbit.fixed(4, dev)
        ph = orbit.phases(Z32.to(torch.complex128), g, s).cpu().numpy()
        Pe = (np.abs(c0[:4].astype(np.complex128)[:, DOM]) ** 2)
        err = 0.0
        for b in range(4):
            for c in range(args.copies):
                ref, _ = E80.tph_phase_np(K_ALL[DOM], 2048, orbit.eval_g[c], float(orbit.eval_s[c]), Pe[b], K_ALL)
                err = max(err, float(np.abs(ph[b, c] - ref).max()))
        Zp = Z32.to(torch.complex128)[:, None, :] * torch.exp(1j * torch.from_numpy(ph).to(dev))
        em = float(((Zp.abs() - Z32.to(torch.complex128).abs()[:, None]).abs().max() / Z32.abs().max()).item())
        assert err <= 1e-9 and em <= 1e-6, ("self-check 2 (TPh) failed: stop", err, em)
        model.eval()
        o0 = E80.PhaseOrbit(K_ALL, DOM, 2048, 0, 0, k_copies=args.copies, seed=args.seed).to(dev)
        g0, s0 = o0.fixed(4, dev)
        x0 = [x32] + [rebuild((Z32.to(torch.complex128)[:, None, :] * torch.exp(1j * o0.phases(Z32.to(torch.complex128), g0, s0))).to(torch.complex64))[:, c]
                      for c in range(args.copies)]
        fs = model.feat(cis(torch.cat(x0, 0))).view(len(x0), 4, -1)
        e3 = float((F.normalize(fs.mean(0), dim=1) - model.feat(cis(x32))).abs().max().item())
        assert e3 <= 1e-4, ("self-check 3 (|s| = 0) failed: stop", e3)
        chk["tph"] = dict(max_phase_err=err, max_mag_rel_err=em, s0_feature_max_diff=e3,
                          eval_s=orbit.eval_s.tolist(), eval_g=np.round(orbit.eval_g, 6).tolist())
        model.train()
    del c0
log(f"self-checks passed: {chk}")

# ---------------------------------------------------------------- training (shen_lora.py's loop)
Zt = torch.from_numpy(Zall)                     # CPU; batches are moved to the GPU


def batch_loss(lo, n, rx_src, fixed):
    idx = np.array(random.sample(range(n), 64))
    Zb = Zt[torch.from_numpy(lo + idx)].to(dev)
    tx, rx, per = model_out(model, inputs(Zb, fixed))
    yb = Y[lo + idx]
    loss = F.cross_entropy(tx, yb)
    if adv:
        loss = loss + F.cross_entropy(rx, rx_src[torch.from_numpy(idx).to(dev)])
    if per is not None:
        loss = loss + torch.stack([F.cross_entropy(t, yb) for t in per]).mean()
    return loss


hist, lrs = [], []
es_best = rl_best = float("inf")
es_wait = rl_wait = 0
nb = n_tr // 64 if not args.max_batches else min(args.max_batches, n_tr // 64)
nvb = n_va // 64 if not args.max_batches else min(args.max_batches, n_va // 64)
ep = -1
if args.eval_from:   # experiment 117: evaluation only
    assert args.m2, "experiment 117 evaluates the phase-orbit model (--m2)"
    model.load_state_dict(torch.load(args.eval_from, map_location=dev))
    chk['exp117_eval_from'] = dict(path=args.eval_from, md5=md5(args.eval_from))
for ep in range(0 if args.eval_from else args.max_epochs):
    model.train()
    for _ in range(nb):
        loss = batch_loss(0, n_tr, R[:n_tr], fixed=False)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        vl = float(np.mean([batch_loss(n_tr, n_va, R_va, fixed=True).item() for _ in range(nvb)]))
    hist.append(vl)
    lrs.append(opt.param_groups[0]["lr"])
    if ep % 10 == 0:
        mem = f" peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB" if dev == "cuda" else ""
        log(f"ep {ep} val_loss {vl:.4f} lr {lrs[-1]:.1e}{mem}")
    if vl < rl_best:
        rl_best, rl_wait = vl, 0
    else:
        rl_wait += 1
        if rl_wait >= 10:
            for g_ in opt.param_groups:
                g_["lr"] *= 0.2
            rl_wait = 0
    if vl < es_best:
        es_best, es_wait = vl, 0
    else:
        es_wait += 1
        if es_wait >= 20 and ep > 0:
            break
if not args.eval_from:
    torch.save(model.state_dict(), os.path.join(args.outdir, f"{name}.pt"))
log(f"trained, {ep + 1} epochs; testing")

# ---------------------------------------------------------------- test (no noise, fixed copies), softmax saved
acc, probs = {}, {}
model.eval()
for rx in TEST:
    Zx, y = load_spec(f"{rx}_test")
    with torch.no_grad():
        prob = torch.cat([torch.softmax(model_out(model, inputs(torch.from_numpy(Zx[i:i + 100]).to(dev), True, noise=False))[0], 1)
                          for i in range(0, len(y), 100)]).cpu().numpy()
    probs[f"p_{rx}"], probs[f"y_{rx}"] = prob.astype(np.float32), y
    if args.eval_from:   # experiment 117: one pass of the network on copy 0 only
        with torch.no_grad():
            prob1 = torch.cat([torch.softmax(model_out(model, inputs(torch.from_numpy(Zx[i:i + 100]).to(dev), True, noise=False)[:1])[0], 1)
                               for i in range(0, len(y), 100)]).cpu().numpy()
        probs[f"p1_{rx}"] = prob1.astype(np.float32)
    fused = prob.copy()
    for d in range(10):  # edge_clf packet fusion, per device in file order
        pd = prob[y == d]
        fd = pd.copy()
        for k in range(5, len(pd)):
            fd[k] = pd[k - 5:k].mean(0)
        fused[y == d] = fd
    acc[rx] = dict(single=float((prob.argmax(1) == y).mean()), fused5=float((fused.argmax(1) == y).mean()), train=rx in train_rx)
    if args.eval_from:
        acc[rx]["single_k1"] = float((prob1.argmax(1) == y).mean())
np.savez(os.path.join(args.outdir, f"probs_{name}.npz"), **probs)
chk_lab = np.load(os.path.join(args.outdir, f"probs_{name}.npz"))
for rx in TEST:
    assert np.array_equal(chk_lab[f"y_{rx}"], np.load(os.path.join(args.spec, f"{rx}_test_y.npy")).astype(np.int64)), ("self-check 5 failed: stop", rx)
chk["labels_saved"] = True
res = dict(config=args.config, seed=args.seed, m2=args.m2, smin=args.smin, smax=args.smax, copies=args.copies, fix_val_bug=args.fix_val_bug,
           train_rx=train_rx, split=split, epochs_run=ep + 1, batches_per_epoch=nb, best_val_loss=es_best, val_losses=hist, lrs=lrs,
           device=dev, minutes=round((time.time() - t0) / 60, 1), acc=acc, selfcheck=chk,
           script_md5=md5(os.path.abspath(__file__)), e80_md5=md5(E80.__file__))
json.dump(res, open(os.path.join(args.outdir, f"{name}.json"), "w"), indent=1)
un = [rx for rx in TEST if rx not in train_rx]
log(f"done: unseen {len(un)} mean single {100 * np.mean([acc[r]['single'] for r in un]):.2f}")
print("SHEN LORA2 DONE", flush=True)
