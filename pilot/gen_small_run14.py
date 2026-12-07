"""Builds small_run14.py from small_run13.py (md5 034f3d5f...) by exact string replacements; every old string must occur
exactly once. Experiment 62 (pre-registered in 千问实验记录.md, 2026-12-04 11:07): orbit regularisers for arm O."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run13.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("034f3d5f"), "small_run13.py changed"
out = os.path.join(here, "small_run14.py")
assert not os.path.exists(out), "small_run14.py exists: not overwritten"
R = []
R.append(('"""Experiment 61 (pre-registered',
          '''"""Experiment 62 (pre-registered in 千问实验记录.md, 2026-12-04 11:07; user "那怎么增强正则", "登记并排队"): regularisers
inside arm O (orbit pooling), no data augmentation:
  --orbit_loss sup  (OPS): + orbit_lambda x mean over branches of the cross-entropy of head(h_s) (same head);
  --orbit_loss cons (OPC): + orbit_lambda x mean over branches of KL(p_avg || p_s), p_avg without gradient;
  --orbit_drop K    (OPD): in training each sample averages a random subset of K branches (generator seeded seed + 29);
                           in evaluation all branches;
  --wd, --label_smooth (OPR, diagnostic): Adam weight decay and label smoothing.
Set-up check at start-up (registered): OPD rows hold exactly K branches with weights summing to 1 (RNG forked, so the
training streams are untouched). A non-finite loss stops the run (as before).
All other behaviour: small_run13.py's code, unchanged. small_run13.py's docstring follows.

Experiment 61 (pre-registered'''))
R.append(('p.add_argument("--orbit_step", type=int, default=1, help="arm O: spacing of the orbit set")',
          'p.add_argument("--orbit_step", type=int, default=1, help="arm O: spacing of the orbit set")\n'
          'p.add_argument("--orbit_loss", default="none", choices=["none", "sup", "cons"], help="arm O: orbit regulariser")\n'
          'p.add_argument("--orbit_lambda", type=float, default=1.0)\n'
          'p.add_argument("--orbit_drop", type=int, default=0, help="arm O: branches averaged per sample in training (0 = all)")\n'
          'p.add_argument("--wd", type=float, default=0.0, help="Adam weight decay")\n'
          'p.add_argument("--label_smooth", type=float, default=0.0)'))
R.append(("{f'_m{a.orbit_max}s{a.orbit_step}' if a.arm == 'O' else ''}",
          "{f'_m{a.orbit_max}s{a.orbit_step}' if a.arm == 'O' else ''}"
          "{f'_o{a.orbit_loss}' if (a.arm == 'O' and a.orbit_loss != 'none') else ''}"
          "{f'_d{a.orbit_drop}' if (a.arm == 'O' and a.orbit_drop) else ''}{'_reg' if (a.wd or a.label_smooth) else ''}"))
R.append(('        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)\n',
          '        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)\n'
          '        self.drop_k, self.keep_branches, self.gen, self.branch_logits, self.last_w = 0, False, None, None, None   # experiment 62\n'))
R.append(('''        h = self.body(Sm.reshape(n * m, 2, N)).reshape(n, m, -1).mean(1)
        return h, self.head(self.drop(h))''',
          '''        H = self.body(Sm.reshape(n * m, 2, N)).reshape(n, m, -1)
        if self.training and self.drop_k:   # experiment 62 OPD: each sample averages a random subset of drop_k branches
            idx = torch.rand(n, m, device=H.device, generator=self.gen).argsort(1)[:, :self.drop_k]
            w = torch.zeros(n, m, device=H.device, dtype=H.dtype).scatter_(1, idx, 1.0 / self.drop_k)
            self.last_w = w
            h = (H * w[..., None]).sum(1)
        else:
            h = H.mean(1)
        if self.training and self.keep_branches:   # experiment 62 OPS / OPC: per-branch logits for the orbit loss
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))'''))
R.append(('    assert _eq <= 1e-6, "arm O orbit implementation differs from rolled windows: stop"\n',
          '''    assert _eq <= 1e-6, "arm O orbit implementation differs from rolled windows: stop"
    model.gen = torch.Generator(device=DEV)   # experiment 62 set-up
    model.gen.manual_seed(a.seed + 29)
    model.drop_k, model.keep_branches = a.orbit_drop, a.orbit_loss != "none"
    chk["exp62"] = dict(orbit_loss=a.orbit_loss, orbit_lambda=a.orbit_lambda, orbit_drop=a.orbit_drop, wd=a.wd, label_smooth=a.label_smooth)
    if a.orbit_drop:   # registered check: exactly K branches per row, weights summing to 1; RNG streams untouched
        _gs = model.gen.get_state()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEV == "cuda" else []):
            model.train()
            with torch.no_grad():
                model(torch.from_numpy(xs[:32]).to(DEV))
        model.gen.set_state(_gs)
        _w = model.last_w
        chk["exp62"]["drop_check"] = dict(row_sum_maxerr=float((_w.sum(1) - 1).abs().max()), nonzero=sorted(set((_w > 0).sum(1).tolist())))
        log(f"self-check exp62 drop (rows hold exactly {a.orbit_drop} branches, weights sum to 1): {chk['exp62']['drop_check']}")
        assert chk["exp62"]["drop_check"]["row_sum_maxerr"] <= 1e-6 and chk["exp62"]["drop_check"]["nonzero"] == [a.orbit_drop], "OPD check failed: stop"
'''))
R.append(('opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=0.0)', 'opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)'))
R.append(('\nPROTO = torch.zeros(', '''
OL = []   # experiment 62: orbit-loss values of the epoch


def orbit_extra(out, y):
    """experiment 62: label smoothing (OPR) and the orbit loss (OPS: per-branch CE; OPC: KL(p_avg || p_s))"""
    extra = 0.0
    if a.label_smooth:   # (1 - e) NLL + e x uniform cross-entropy
        extra = extra + a.label_smooth * (-(out.mean(1)).mean() - F.nll_loss(out, y))
    if a.orbit_loss != "none":
        lb = F.log_softmax(model.branch_logits, -1)   # (n, m, C)
        if a.orbit_loss == "sup":
            reg = -lb.gather(2, y[:, None, None].expand(-1, lb.shape[1], 1)).mean()
        else:
            od = out.detach()[:, None, :]
            reg = (od.exp() * (od - lb)).sum(-1).mean()
        OL.append(float(reg))
        extra = extra + a.orbit_lambda * reg
    return extra


PROTO = torch.zeros('''))
R.append(('                loss = loss + proto_step(h_, yb, sb.to(DEV), ep)\n',
          '                loss = loss + proto_step(h_, yb, sb.to(DEV), ep)\n'
          '            if a.arm == "O" and (a.orbit_loss != "none" or a.label_smooth):   # experiment 62\n'
          '                loss = loss + orbit_extra(out, yb)\n'))
R.append(('proto=float(np.mean(PL)) if PL else None))', 'proto=float(np.mean(PL)) if PL else None, orbit=float(np.mean(OL)) if OL else None))'))
R.append(('\n    PL.clear()\n', '\n    PL.clear()\n    OL.clear()\n'))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
