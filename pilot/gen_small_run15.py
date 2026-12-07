"""Builds small_run15.py from small_run14.py (md5 f3b495ea...) by exact string replacements; every old string must occur
exactly once. Experiment 63 (pre-registered in 千问实验记录.md, 2026-12-04 14:21): --eval_from (evaluation only, with
weights of an earlier run and a possibly different orbit set) and label smoothing for every arm."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run14.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("f3b495ea"), "small_run14.py changed"
out = os.path.join(here, "small_run15.py")
assert not os.path.exists(out), "small_run15.py exists: not overwritten"
R = [
    ('"""Experiment 62 (pre-registered',
     '''"""Experiment 63 (pre-registered in 千问实验记录.md, 2026-12-04 14:21; user "登记并跑"):
  --eval_from PATH ({r} = fold, {seed} = seed): no training; the weights of an earlier run are loaded and evaluated as
                   usual (sets, probs, zero-padded shifts); for arm O the orbit set of THIS call is used (e.g.
                   --orbit_max 0 = only the unshifted branch). The tag gets "_ev".
  --label_smooth   now acts in every arm (before: arm O only); TAR = TA + --wd 1e-4 --label_smooth 0.1.
All other behaviour: small_run14.py's code, unchanged. small_run14.py's docstring follows.

Experiment 62 (pre-registered'''),
    ('p.add_argument("--label_smooth", type=float, default=0.0)',
     'p.add_argument("--label_smooth", type=float, default=0.0)\n'
     'p.add_argument("--eval_from", default="", help="experiment 63: evaluate these weights ({r}, {seed}) without training")'),
    ("{'_reg' if (a.wd or a.label_smooth) else ''}", "{'_reg' if (a.wd or a.label_smooth) else ''}{'_ev' if a.eval_from else ''}"),
    ('            if a.arm == "O" and (a.orbit_loss != "none" or a.label_smooth):   # experiment 62\n',
     '            if a.label_smooth or (a.arm == "O" and a.orbit_loss != "none"):   # experiments 62, 63\n'),
    ('\nbest_state, best_ep = None, 0\n',
     '''
best_state, best_ep = None, 0
if a.eval_from:   # experiment 63: evaluation only
    _p = a.eval_from.format(r=a.round, seed=a.seed)
    _ck = torch.load(_p, map_location=DEV, weights_only=False)
    model.load_state_dict(_ck["state"])
    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    best_ep = int(_ck["epoch"])
    chk["exp63_eval_from"] = dict(path=_p, epoch=best_ep, trained_args={k: _ck["args"].get(k) for k in
                                  ("arm", "orbit_max", "orbit_step", "orbit_loss", "orbit_drop", "shift_aug", "round", "seed")},
                                  eval_shifts=(model.shifts.tolist() if a.arm == "O" else None))
    log(f"exp63 evaluation only: {chk['exp63_eval_from']}")
    assert _ck["args"]["arm"] == a.arm and _ck["args"]["round"] == a.round and _ck["args"]["seed"] == a.seed, "weights do not match: stop"
    a.epochs = 0
'''),
]
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
