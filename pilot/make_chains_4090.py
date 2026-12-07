"""Chains + pool_dyn.py job file for the decisive equalized test on lib613server's RTX 4090 (2026-11-09).
Same pipeline as make_align_chains.py --eq (author's unmodified main.py through align_run.py, stage 1 FAN only:
CR train+test -> CRD test, 3 seeds x 4 test rounds), but with the server's Linux paths. Because a comparison must not
mix machines, the non-equalized reference arm (FAN, no alignment) is rerun here too:
  EQ_<align|none>_s<seed>_r<r>   ManyRx equalized,      blind LO alignment on / off   (24 chains)
  NE_none_s<seed>_r<r>           ManyRx non-equalized,  no alignment                  (12 chains; the 4060 value was 89.4 CR)
Logs: ROOT/runs/align_eq/train and ROOT/runs/align_ne/train (summarize each with summarize_align.py).
usage: python3 make_chains_4090.py OUT_DIR [--smoke]     (OUT_DIR is uploaded to ROOT/pilot/<basename OUT_DIR>)
"""
import json
import os
import sys

out, smoke = sys.argv[1], "--smoke" in sys.argv
ROOT = "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
CODE = f"{ROOT}/baselines/train/IB-RFF"
HOOK = f"{ROOT}/baselines/hook/align_run.py"
SEEDS = (2023,) if smoke else (2023, 2024, 2025)
ROUNDS = (0,) if smoke else (0, 1, 2, 3)
EPOCHS = "1" if smoke else "200"
TAG = "_smoke" if smoke else ""
SETS = {"EQ": ("equalized", ("align",) if smoke else ("align", "none"), "align_eq"),
        "NE": ("non_equalized", ("none",), "align_ne")}
os.makedirs(out, exist_ok=True)


def step(log, work, arm, eq, seed, r, exp, state):
    return [log, HOOK, "--code", CODE, "--workdir", f"{work}/{arm}", "--align", arm, "--eq", eq, "--",
            "--dataset_name", "ManyRx", "--exp", exp, "--patch_size", "16", "--test_round", str(r),
            "--pre_train", "0", "--alpha", "0.0", "--code_state", state, "--epochs", EPOCHS,
            "--batch_size", "128", "--lr", "0.001", "--seed", str(seed), "--gpu", "0"]


jobs = ["# 4090: FAN stage 1 + blind LO alignment, ManyRx equalized (align/none) + non-equalized reference (none), "
        "author protocol, 3 seeds (2026-11-09)"]
for seed in SEEDS:
    for r in ROUNDS:
        for pfx, (eq, arms, sub) in SETS.items():
            logs, work = f"{ROOT}/runs/{sub}/train{TAG}", f"{ROOT}/baselines/runs_{sub}{TAG}"
            for arm in arms:
                tag = f"{arm}_s{seed}_r{r}"
                steps = [step(f"{logs}/{tag}_FAN_CR.log", work, arm, eq, seed, r, "CR", "train_test"),
                         step(f"{logs}/{tag}_FAN_CRD.log", work, arm, eq, seed, r, "CRD", "only_test")]
                chain = {"cwd": f"{ROOT}/baselines/hook",
                         "env": {"PYTHONPATH": f"{ROOT}/baselines/_shims", "PYTHONUTF8": "1"}, "steps": steps}
                json.dump(chain, open(os.path.join(out, f"{pfx}_{tag}.json"), "w"), indent=1)
                jobs.append(f"{pfx}_{tag}\trun_chain.py {ROOT}/pilot/{os.path.basename(out.rstrip('/'))}/{pfx}_{tag}.json")
open(os.path.join(out, f"jobs{TAG}.txt"), "w", newline="\n").write("\n".join(jobs) + "\n")
print(len(jobs) - 1, "chains")
