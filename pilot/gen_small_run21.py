"""Builds small_run21.py from small_run20.py (md5 2fd8c6b7...) by exact string replacements; every old string must occur
exactly once. Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"): an inner split of the
training receivers, so the perturbation strength can be chosen on held-out training receivers only."""
import hashlib
import os

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "small_run20.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("2fd8c6b7"), "small_run20.py changed"
    out = os.path.join(here, "small_run21.py")
    assert not os.path.exists(out), "small_run21.py exists: not overwritten"
    R = [
        ('"""Experiment 77 (pre-registered',
         '''"""Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"):
  --inner k/K   the training receivers of --round are cut into K contiguous blocks; block k is held out. Training uses the
                other blocks; the sets CR / CRD become the held-out training receivers (days 1-2 / 3-4); the outer test
                receivers of the round are never used (asserted). Tag gets "_in<k>of<K>".
All other behaviour: small_run20.py's code, unchanged. small_run20.py's docstring follows.

Experiment 77 (pre-registered'''),
        ('p.add_argument("--cis_win", type=int, default=16, help="experiment 77, arm C: CIS frame length (samples)")',
         'p.add_argument("--cis_win", type=int, default=16, help="experiment 77, arm C: CIS frame length (samples)")\n'
         'p.add_argument("--inner", default="", help="experiment 78: k/K inner split of the training receivers")'),
        ('AWGN_TAG = ("_awgn" + a.awgn.replace(",", "-")) if a.awgn else ""\n',
         'AWGN_TAG = (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "") + (("_in" + a.inner.replace("/", "of")) if a.inner else "")\n'),
        ('assert (rx_train, rx_test) == dfe.fold_split(a.round)\n',
         '''assert (rx_train, rx_test) == dfe.fold_split(a.round)
OUTER_TEST = list(rx_test)
if a.inner:   # experiment 78: inner split of the training receivers; the outer test receivers are never used
    _k, _K = (int(v) for v in a.inner.split("/"))
    _n = len(rx_train)
    _held = list(rx_train[_k * _n // _K:(_k + 1) * _n // _K])
    rx_train, rx_test = [r for r in rx_train if r not in _held], _held
    assert len(rx_test) > 0 and not set(rx_test) & set(OUTER_TEST) and not set(rx_train) & set(OUTER_TEST), "inner split touches the outer test receivers"
    print(f"experiment 78 inner split {a.inner}: train {rx_train} held out {rx_test} (outer test {OUTER_TEST} unused)", flush=True)
'''),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
