"""How much does the strong baseline lose when only a FEW receivers are available for training? (2026-11-10)
Runs the author's UNMODIFIED IB-RFF main.py (stage 1 = plain FAN, alpha 0) on the author's ManyRx protocol
(non-equalized, train days 1-2, CR / CRD on the same 8 test receivers of the fold), but keeps only N of the 24
training receivers. Measurement only: no new method.

The hook replaces main.split_receivers (main.main() calls it by name): the test receivers are the author's fold;
the training receivers are the first N of a permutation of the 24, drawn with RandomState(1000*seed + test_round),
so for one (seed, fold) the subsets are nested (N=2 inside N=4 inside N=8) and different seeds see different subsets.
The global RNG is not touched, so the author's setup_seed / train_test_split behave as usual.
Weights go to WORKDIR/weights (main.py uses a relative path); give every N its own WORKDIR.
--drop_rx IDX ... (added 2026-11-10) removes those receiver indices from the fold's training receivers first; with
--n_rx 0 (default) all remaining training receivers are kept (e.g. fold 1 without its only B210, index 5). Without
--drop_rx the behaviour is the original one (--n_rx N must then be > 0).
usage: python fewrx_run.py --code DIR --workdir DIR --n_rx N [--drop_rx IDX ...] -- MAIN_ARGS
"""
import argparse
import json
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--n_rx", type=int, default=0, help="keep N training receivers; 0 = keep all (only with --drop_rx)")
p.add_argument("--drop_rx", type=int, nargs="*", default=[],
               help="receiver indices removed from the fold's training receivers before the N are drawn")
a, rest = p.parse_known_args()
rest = [r for r in rest if r != "--"]
assert a.n_rx > 0 or a.drop_rx, "give --n_rx N (>0) and/or --drop_rx IDX ..."

sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
os.chdir(a.workdir)
sys.argv = ["main.py"] + rest
import main  # noqa: E402  (the author's main.py; nothing runs at import except definitions)

conf = main.parse_args()
orig = main.split_receivers


def subset(all_num, all_test_round, test_round):
    train, test = orig(all_num, all_test_round, test_round)
    if a.drop_rx:
        assert all(d in [int(t) for t in train] for d in a.drop_rx), (a.drop_rx, list(train))
        train = [t for t in train if int(t) not in a.drop_rx]
        if a.n_rx == 0:
            return sorted(int(t) for t in train), test
    assert 1 <= a.n_rx <= len(train), (a.n_rx, len(train))
    perm = np.random.RandomState(1000 * conf.seed + test_round).permutation(len(train))
    return sorted(int(train[i]) for i in perm[:a.n_rx]), test


rx_num = 32 if conf.dataset_name == "ManyRx" else 12
tr, te = subset(rx_num, conf.all_test_round, conf.test_round)
info = {"n_rx": a.n_rx, "train_rx": tr, "test_rx": te, "args": rest}
if a.drop_rx:
    info["drop_rx"] = a.drop_rx
json.dump(info, open(f"fewrx_info_r{conf.test_round}_s{conf.seed}_{conf.exp}.json", "w"), indent=1)
main.split_receivers = subset
print(f"[fewrx_run] n_rx={a.n_rx} drop={a.drop_rx} train={tr} test={te} workdir={a.workdir}", flush=True)
main.main()
