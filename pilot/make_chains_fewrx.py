"""Chains for the few-training-receiver curve of plain FAN on lib613server's RTX 4090 (2026-11-10).
FAN = IB-RFF stage 1 (alpha 0), author's ManyRx protocol (non-equalized), through fewrx_run.py:
  FEW_n<N>_s<seed>_r<r>   N = 2, 4, 8 training receivers out of the fold's 24   (36 chains)
  DROP_s<seed>_r1         fold 1 without its only training B210 (receiver index 5, 3-19)   (3 chains)
  DROP_s<seed>_r3         fold 3 without its only training X310 (receiver index 23, 23-1)  (3 chains)
The N = 24 point is NE_none_s<seed>_r<r> of make_chains_4090.py (same machine, same seeds and folds).
Each chain: CR train+test -> CRD test (loads the CR checkpoint).
Logs: ROOT/runs/fewrx/train{_smoke}/n<N>_s<seed>_r<r>_FAN_{CR,CRD}.log and drop_s<seed>_r<r>_FAN_{CR,CRD}.log
Also writes jobs_all.txt (78 chains): the 12 NE_none chains of chains_4090 first, then the 6 DROP chains, then seed by
seed the 24 EQ chains of chains_4090 and the 36 FEW chains.
--smoke: FEW_n2_s2023_r0 and DROP_s2023_r1 with 1 epoch (jobs_smoke.txt).
usage: python3 make_chains_fewrx.py OUT_DIR [--smoke]     (OUT_DIR is ROOT/pilot/<basename OUT_DIR> on the server)
"""
import json
import os
import sys

out, smoke = sys.argv[1], "--smoke" in sys.argv
ROOT = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
CODE = f"{ROOT}/baselines/train/IB-RFF"
HOOK = f"{ROOT}/baselines/hook/fewrx_run.py"
SEEDS = (2023,) if smoke else (2023, 2024, 2025)
ROUNDS = (0,) if smoke else (0, 1, 2, 3)
NS = (2,) if smoke else (2, 4, 8)
DROPS = ((1, 5),) if smoke else ((1, 5), (3, 23))     # (test round, receiver index removed from its training set)
EPOCHS = "1" if smoke else "200"
TAG = "_smoke" if smoke else ""
LOGS = f"{ROOT}/runs/fewrx/train{TAG}"
SUB = os.path.basename(out.rstrip("/"))
os.makedirs(out, exist_ok=True)


def step(log, workdir, sel, seed, r, exp, state):
    return [log, HOOK, "--code", CODE, "--workdir", workdir] + sel + ["--",
            "--dataset_name", "ManyRx", "--exp", exp, "--patch_size", "16", "--test_round", str(r),
            "--pre_train", "0", "--alpha", "0.0", "--code_state", state, "--epochs", EPOCHS,
            "--batch_size", "128", "--lr", "0.001", "--seed", str(seed), "--gpu", "0"]


def write_chain(name, tag, workdir, sel, seed, r):
    chain = {"cwd": f"{ROOT}/baselines/hook",
             "env": {"PYTHONPATH": f"{ROOT}/baselines/_shims", "PYTHONUTF8": "1"},
             "steps": [step(f"{LOGS}/{tag}_FAN_CR.log", workdir, sel, seed, r, "CR", "train_test"),
                       step(f"{LOGS}/{tag}_FAN_CRD.log", workdir, sel, seed, r, "CRD", "only_test")]}
    json.dump(chain, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
    return f"{name}\trun_chain.py {ROOT}/pilot/{SUB}/{name}.json"


few, drop = {}, []
for seed in SEEDS:
    for r in ROUNDS:
        for n in NS:
            tag = f"n{n}_s{seed}_r{r}"
            few.setdefault(seed, []).append(write_chain(f"FEW_{tag}", tag, f"{ROOT}/baselines/runs_fewrx{TAG}/n{n}",
                                                        ["--n_rx", str(n)], seed, r))
for seed in SEEDS:
    for r, idx in DROPS:
        tag = f"drop_s{seed}_r{r}"
        drop.append(write_chain(f"DROP_s{seed}_r{r}", tag, f"{ROOT}/baselines/runs_fewrx{TAG}/drop",
                                ["--drop_rx", str(idx)], seed, r))
if smoke:
    open(os.path.join(out, "jobs_smoke.txt"), "w", newline="\n").write(
        "# 4090 smoke (1 epoch): FEW n2 + DROP fold 1 (2026-11-10)\n" + "\n".join(few[2023] + drop) + "\n")
else:
    open(os.path.join(out, "jobs.txt"), "w", newline="\n").write(
        "# 4090: plain FAN with N = 2/4/8 training receivers, and with the only B210 / X310 removed (2026-11-10)\n"
        + "\n".join(sum(few.values(), []) + drop) + "\n")
    old = [ln for ln in open(os.path.join(os.path.dirname(out.rstrip("/")), "chains_4090", "jobs.txt"),
                             encoding="utf-8").read().splitlines() if ln and not ln.startswith("#")]
    ne = [ln for ln in old if ln.startswith("NE_none_")]
    eq = [ln for ln in old if ln.startswith("EQ_")]
    assert len(ne) == 12 and len(eq) == 24 and len(old) == 36, (len(ne), len(eq), len(old))
    merged = ["# 4090 merged queue (2026-11-10): 12 NE_none, 6 DROP, then seed by seed 24 EQ (chains_4090) + 36 FEW"]
    merged += ne + drop
    for seed in SEEDS:
        merged += [ln for ln in eq if f"_s{seed}_" in ln.split("\t")[0]] + few[seed]
    assert len(merged) - 1 == 78 and len(set(ln.split("\t")[0] for ln in merged[1:])) == 78
    open(os.path.join(out, "jobs_all.txt"), "w", newline="\n").write("\n".join(merged) + "\n")
print(sum(len(v) for v in few.values()), "few-receiver chains,", len(drop), "drop chains")
