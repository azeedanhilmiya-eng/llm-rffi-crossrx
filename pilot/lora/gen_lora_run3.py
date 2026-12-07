"""Builds lora_run3.py from lora_run2.py (md5 cc872886...) by exact string replacements; every old string must occur
exactly once. Experiment 71 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
the phase-only (TQ, TPh) and magnitude-only (TMag) perturbations of small_run18 / small_run19 on Shen's LoRa data."""
import hashlib
import os

PERT = '''UK = KB / (K // 2)   # experiment 71: u in [-1, 1) on the kept bins
LEG = torch.stack([UK, (3 * UK ** 2 - 1) / 2, (5 * UK ** 3 - 3 * UK) / 2, (35 * UK ** 4 - 30 * UK ** 2 + 3) / 8], 1)
DLEG = torch.stack([torch.ones_like(UK), 3 * UK, (15 * UK ** 2 - 3) / 2, (35 * UK ** 3 - 15 * UK) / 2], 1)


def pert_apply(Xc, s, rng):
    """experiment 71: Xc (m, K) complex128 kept bins (k = -1024..1023), s (m,) float64 tensor of signed doses ->
    (perturbed spectra, aux); power is not restored here.
      TQ:   exp(-j 2 pi s (k - kc)^2 / K^2), kc = energy centroid; aux = group delay 2 s (k - kc) / K (samples at 250 kHz);
      TPh:  small_run19's random smooth all-pass (Gaussian weights on P2..P4, RMS phase 0.46832 |s| rad, energy-weighted
            mean group delay removed); aux = group delay;
      TMag: small_run19's random smooth gain (Gaussian weights on P1..P4, RMS --mag_db dB); aux = gain in dB."""
    P = Xc.abs() ** 2
    Ps = P.sum(1, keepdim=True).clamp_min(1e-30)
    if a.arm == "TQ":
        kc = (P * KB).sum(1, keepdim=True) / Ps
        return Xc * torch.exp(-2j * math.pi * s[:, None] * (KB[None] - kc) ** 2 / K ** 2), 2 * s[:, None] * (KB[None] - kc) / K
    if a.arm == "TPh":
        g = torch.from_numpy(rng.randn(len(s), 3)).to(DEV)
        f = g @ LEG[:, 1:].T
        fm = f.mean(1, keepdim=True)
        nrm = ((f - fm) ** 2).mean(1, keepdim=True).sqrt()
        A = 0.46832 * s.abs()[:, None]
        tau = (A / math.pi) * (g @ DLEG[:, 1:].T) / nrm
        tbar = (P * tau).sum(1, keepdim=True) / Ps
        return Xc * torch.exp(1j * (-A * (f - fm) / nrm + 2 * math.pi * KB[None] * tbar / K)), tau - tbar
    h = torch.from_numpy(rng.randn(len(s), 4)).to(DEV) @ LEG.T
    h = (h - h.mean(1, keepdim=True)) / ((h - h.mean(1, keepdim=True)) ** 2).mean(1, keepdim=True).sqrt()
    return Xc * 10 ** (a.mag_db * h / 20), a.mag_db * h


if a.arm in ("TQ", "TPh", "TMag"):   # experiment 71 self-checks (registered), on 64 training packets with |s| = 20
    _Xc = torch.complex(X[:64, 0].double(), X[:64, 1].double())
    _Y, _aux = pert_apply(_Xc, torch.full((64,), 20.0, dtype=torch.float64, device=DEV), np.random.RandomState(71))
    _P = _Xc.abs() ** 2
    _c = {}
    if a.arm in ("TQ", "TPh"):
        _c["mean_group_delay_within_1"] = float((((_P * _aux).sum(1) / _P.sum(1)).abs() <= 1).double().mean())
        _c["mag_change"] = float(((_Y.abs() - _Xc.abs()).abs().max(1).values / _Xc.abs().max(1).values).max())
        _rows = (_Xc.abs().min(1).values > 1e-12).cpu().numpy()
        _ph = torch.angle(_Y * torch.conj(_Xc)).cpu().numpy()[_rows]
        _num = -(K / (2 * np.pi)) * np.diff(np.unwrap(_ph, axis=1), axis=1)
        _tau = _aux.cpu().numpy()[_rows]
        _c["rows_checked"] = int(_rows.sum())
        _c["num_vs_formula"] = float(np.abs(_num - 0.5 * (_tau[:, 1:] + _tau[:, :-1])).max()) if _rows.any() else float("nan")
    else:
        _ok = _Xc.abs() > 1e-9 * _Xc.abs().max(1, keepdim=True).values
        _c["phase_change"] = float(torch.angle(_Y * torch.conj(_Xc))[_ok].abs().max())
        _c["rms_db"] = float(((_aux ** 2).mean(1).sqrt() - a.mag_db).abs().max())
    chk["exp71"] = _c
    log(f"self-check exp71 ({a.arm}): {_c}")
    if a.arm in ("TQ", "TPh"):
        assert _c["mean_group_delay_within_1"] >= 0.9 and _c["mag_change"] <= 1e-9 and _c["rows_checked"] >= 32 \\
            and _c["num_vs_formula"] <= 0.5, "exp71 self-check failed: stop"
    else:
        assert _c["phase_change"] <= 1e-9 and _c["rms_db"] <= 1e-6, "exp71 self-check failed: stop"
'''

PBATCH = '''def pert_batch(xb):
    """experiment 71: TQ / TPh / TMag with probability 0.5, |s| uniform integer in [--pmin, --pmax], random sign
    (RandomState(seed + 7), as TA); the kept-band power of every packet is restored"""
    n = xb.shape[0]
    pick = np.nonzero(SA_RNG.rand(n) < 0.5)[0]
    SA["seen"] += n
    SA["shifted"] += len(pick)
    if len(pick) == 0:
        return xb
    s = torch.from_numpy(np.array([SA_RNG.randint(a.pmin, a.pmax + 1) * (1 if SA_RNG.rand() < 0.5 else -1) for _ in pick], np.float64)).to(DEV)
    it = torch.from_numpy(pick).to(DEV)
    Xc = torch.complex(xb[it, 0].double(), xb[it, 1].double())
    Y, _ = pert_apply(Xc, s, SA_RNG)
    Y = Y * ((Xc.abs() ** 2).sum(1, keepdim=True) / (Y.abs() ** 2).sum(1, keepdim=True).clamp_min(1e-30)).sqrt()
    out = xb.clone()
    out[it] = torch.stack([Y.real, Y.imag], 1).float()
    return out


'''

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "lora_run2.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("cc872886"), "lora_run2.py changed"
    out = os.path.join(here, "lora_run3.py")
    assert not os.path.exists(out), "lora_run3.py exists: not overwritten"
    R = [
        ('"""Experiment 67 (pre-registered',
         '''"""Experiment 71 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
  arms TQ, TPh, TMag (TinyL, as T0) train with small_run18 / small_run19's phase-only and magnitude-only perturbations,
  applied to the 2048 kept bins as if they were the window (N = K = 2048, signed bins k = -1024..1023, group delay in
  samples at 250 kHz): probability 0.5, |s| uniform integer in [--pmin, --pmax] with random sign (RandomState(seed + 7)),
  TMag with RMS gain ripple --mag_db; the kept-band power of every packet is restored. Tags: lora_TQ<pmax>, lora_TPh<pmax>,
  lora_TMag<db>. Self-checks (registered) on 64 training packets with |s| = 20: TQ / TPh keep the magnitude (<= 1e-9
  relative), |energy-weighted mean group delay| <= 1 sample for >= 90 %, group-delay formula within 0.5 sample of the
  numerical one; TMag keeps the phase (<= 1e-9 rad) and has RMS ripple --mag_db (<= 1e-6 dB).
All other behaviour: lora_run2.py's code, unchanged. lora_run2.py's docstring follows.

Experiment 67 (pre-registered'''),
        ('p.add_argument("--arm", choices=["T0", "TA", "O"], required=True)',
         'p.add_argument("--arm", choices=["T0", "TA", "O", "TQ", "TPh", "TMag"], required=True)\n'
         'p.add_argument("--pmin", type=int, default=3, help="experiment 71: smallest |s| of TQ / TPh")\n'
         'p.add_argument("--pmax", type=int, default=20, help="experiment 71: largest |s| of TQ / TPh")\n'
         'p.add_argument("--mag_db", type=float, default=6.0, help="experiment 71: RMS gain ripple of TMag (dB)")'),
        ('TAG = f"lora_{a.arm}{\'R\' if',
         'SUF = str(a.pmax) if a.arm in ("TQ", "TPh") else (f"{a.mag_db:g}" if a.arm == "TMag" else "")\n'
         'TAG = f"lora_{a.arm}{SUF}{\'R\' if'),
        ('if a.selfcheck_only:\n    log("self-check only: done")\n',
         PERT + 'if a.selfcheck_only:\n    log("self-check only: done")\n'),
        ('def run_eval(Xe, ye, bs=256):\n', PBATCH + 'def run_eval(Xe, ye, bs=256):\n'),
        ('        if a.arm == "TA":\n            xb = shift_batch(xb)\n',
         '        if a.arm == "TA":\n            xb = shift_batch(xb)\n'
         '        elif a.arm in ("TQ", "TPh", "TMag"):   # experiment 71\n            xb = pert_batch(xb)\n'),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
