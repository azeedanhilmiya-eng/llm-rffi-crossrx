"""Builds small_run12.py (= the fixed small_run11.py; the first small_run11.py put the device into chk before the
front-end check, which iterates over chk: TypeError at start-up) from small_run10.py (md5 a98f0e38...) by exact string replacements; every old string must occur
exactly once. 2026-12-04 10:2x: the server's GPU is unusable (NVIDIA driver/library mismatch, kernel 580.178 vs library
580.196 after an automatic upgrade); the device falls back to the CPU (threads: RFFI_THREADS, default 12). No other change."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run10.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("a98f0e38"), "small_run10.py changed"
out = os.path.join(here, "small_run12.py")
assert not os.path.exists(out), "small_run12.py exists: not overwritten"
R = [
    ('DEV = "cuda"\n', 'DEV = "cuda" if torch.cuda.is_available() else "cpu"   # small_run11: CPU fallback (GPU driver mismatch, 12-04)\n'
                       'if DEV == "cpu":\n    torch.set_num_threads(int(os.environ.get("RFFI_THREADS", "12")))\n'),
    ('_rng_cpu, _rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()',
     '_rng_cpu, _rng_cuda = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if DEV == "cuda" else None)'),
    ('\ntorch.cuda.set_rng_state_all(_rng_cuda)\n', '\nif _rng_cuda is not None:\n    torch.cuda.set_rng_state_all(_rng_cuda)\n'),
    ('parameters, torch {torch.__version__}")', 'parameters, torch {torch.__version__}, device {DEV}, threads {torch.get_num_threads()}")'),
    ('assert all(v["feat"] <= 1e-4 and v["scal"] <= 1e-4 for v in chk.values()), "front-end self-check failed: stop"\n',
     'assert all(v["feat"] <= 1e-4 and v["scal"] <= 1e-4 for v in chk.values()), "front-end self-check failed: stop"\n'
     'chk["device"] = dict(name=DEV, threads=torch.get_num_threads())   # small_run11 (after the front-end check)\n'),
]
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
