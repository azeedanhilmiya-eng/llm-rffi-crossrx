"""Chains for the 'drop bad training packets' pilot of plain FAN on lib613server's RTX 4090 (2026-11-10).
FAN = IB-RFF stage 1 (alpha 0), author's ManyRx protocol (non-equalized), through pktfilter_run.py (--th 10 dB):
  PF_snr10_s<seed>_r<r>   3 seeds x 4 folds (12 chains), each CR train+test -> CRD test (loads the CR checkpoint)
The control arm is NE_none_s<seed>_r<r> of make_chains_4090.py (same machine, seeds, folds and arguments; already run).
Logs: ROOT/runs/pktfilter/train{_smoke}/snr10_s<seed>_r<r>_FAN_{CR,CRD}.log
--smoke: PF_snr10_s2023_r0 with 1 epoch (jobs_smoke.txt).
usage: python3 make_chains_pktfilter.py OUT_DIR [--smoke]     (OUT_DIR is ROOT/pilot/<basename OUT_DIR> on the server)
"""
import json
import os
import sys

out, smoke = sys.argv[1], "--smoke" in sys.argv
ROOT = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
CODE = f"{ROOT}/baselines/train/IB-RFF"
HOOK = f"{ROOT}/baselines/hook/pktfilter_run.py"
SEEDS = (2023,) if smoke else (2023, 2024, 2025)
ROUNDS = (0,) if smoke else (0, 1, 2, 3)
EPOCHS = "1" if smoke else "200"
TAG = "_smoke" if smoke else ""
LOGS = f"{ROOT}/runs/pktfilter/train{TAG}"
WORK = f"{ROOT}/baselines/runs_pktfilter{TAG}/snr10"
SUB = os.path.basename(out.rstrip("/"))
os.makedirs(out, exist_ok=True)


def step(log, seed, r, exp, state):
    return [log, HOOK, "--code", CODE, "--workdir", WORK, "--th", "10", "--",
            "--dataset_name", "ManyRx", "--exp", exp, "--patch_size", "16", "--test_round", str(r),
            "--pre_train", "0", "--alpha", "0.0", "--code_state", state, "--epochs", EPOCHS,
            "--batch_size", "128", "--lr", "0.001", "--seed", str(seed), "--gpu", "0"]


jobs = []
for seed in SEEDS:
    for r in ROUNDS:
        tag = f"snr10_s{seed}_r{r}"
        chain = {"cwd": f"{ROOT}/baselines/hook",
                 "env": {"PYTHONPATH": f"{ROOT}/baselines/_shims", "PYTHONUTF8": "1"},
                 "steps": [step(f"{LOGS}/{tag}_FAN_CR.log", seed, r, "CR", "train_test"),
                           step(f"{LOGS}/{tag}_FAN_CRD.log", seed, r, "CRD", "only_test")]}
        json.dump(chain, open(os.path.join(out, f"PF_{tag}.json"), "w"), indent=1)
        jobs.append(f"PF_{tag}\trun_chain.py {ROOT}/pilot/{SUB}/PF_{tag}.json")
name = "jobs_smoke.txt" if smoke else "jobs.txt"
open(os.path.join(out, name), "w", newline="\n").write(
    "# 4090: plain FAN trained without bad packets (L-STF periodicity SNR < 10 dB), author protocol (2026-11-10)\n"
    + "\n".join(jobs) + "\n")
print(len(jobs), "chains")
