"""Builds lora_run5.py from lora_run4.py (md5 c92aefd0...) by exact string replacements; every old string must occur
exactly once. Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"): leave one training
receiver out, so the perturbation strength can be chosen on a held-out training receiver only."""
import hashlib
import os

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "lora_run4.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("c92aefd0"), "lora_run4.py changed"
    out = os.path.join(here, "lora_run5.py")
    assert not os.path.exists(out), "lora_run5.py exists: not overwritten"
    R = [
        ('"""Experiment 76 (pre-registered',
         '''"""Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"):
  --holdout RX  RX (one of the five training receivers) is left out of training and is the only receiver evaluated;
                the 15 unseen receivers are not evaluated. Tag gets "_ho<RX>".
All other behaviour: lora_run4.py's code, unchanged. lora_run4.py's docstring follows.

Experiment 76 (pre-registered'''),
        ('p.add_argument("--cis_win", type=int, default=32, help="experiment 76: CIS frame length (samples at 250 kHz)")',
         'p.add_argument("--cis_win", type=int, default=32, help="experiment 76: CIS frame length (samples at 250 kHz)")\n'
         'p.add_argument("--holdout", default="", help="experiment 78: training receiver left out and evaluated alone")'),
        ('N, K0, K = 8192, 3072, 2048\n',
         '''if a.holdout:   # experiment 78: leave one training receiver out; only it is evaluated
    assert a.holdout in TRAIN, a.holdout
    TRAIN = [r for r in TRAIN if r != a.holdout]
    TEST = [a.holdout]
N, K0, K = 8192, 3072, 2048
'''),
        ('SUF += ("_cis" if a.front == "cis" else "") + (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "")\n',
         'SUF += ("_cis" if a.front == "cis" else "") + (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "")\n'
         'SUF += ("_ho" + a.holdout) if a.holdout else ""\n'),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
