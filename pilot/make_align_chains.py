"""Write the run_chain.py chains + pool_dyn.py job file for plugging the blind LO alignment into FAN / IB-RFF
(2026-11-08). One chain = one (arm, seed, test round), the same 4 steps as the reproduction (IB_r*.json):
stage 1 FAN (alpha 0) CR train+test -> stage 1 CRD test -> stage 2 IB CR (author alpha) -> stage 2 IB CRD (author alpha),
each step run through align_run.py (--align none | align) in the arm's own work directory.
--eq (2026-11-09): the decisive equalized test. Same pipeline on ManyRx EQUALIZED (align_run.py --eq equalized),
stage 1 FAN only (CR train+test -> CRD test), own log / work / chain directories, chain names EQ_<arm>_s<seed>_r<r>.
usage: python3 make_align_chains.py OUT_DIR [--smoke] [--eq]
"""
import json
import os
import sys

out, smoke, eq = sys.argv[1], "--smoke" in sys.argv, "--eq" in sys.argv
CODE = r"D:\rffi\baselines\train\IB-RFF"
HOOK = r"D:\rffi\baselines\hook\align_run.py"
SFX = "_eq" if eq else ""
LOGS = rf"D:\rffi\runs\baselines\align{SFX}\train" if not smoke else rf"D:\rffi\runs\baselines\align{SFX}\smoke"
WORK = rf"D:\rffi\baselines\align_runs{SFX}" if not smoke else rf"D:\rffi\baselines\align_runs{SFX}_smoke"
PFX = "EQ" if eq else "AL"
CHAINS = rf"D:\rffi\baselines\align_chains{SFX}{'_smoke' if smoke else ''}"
ALPHA = {"CR": (0.08, 0.008, 0.004, 0.01), "CRD": (0.01, 0.008, 0.08, 0.004)}   # run_all.sh, ManyRx, per round
SEEDS = (2023,) if smoke else (2023, 2024, 2025)
EPOCHS = "1" if smoke else "200"
os.makedirs(os.path.join(out, "chains"), exist_ok=True)


def step(log, arm, seed, r, exp, pre, alpha, state):
    return [log, HOOK, "--code", CODE, "--workdir", WORK + "\\" + arm, "--align", arm]\
        + (["--eq", "equalized"] if eq else []) + ["--",
            "--dataset_name", "ManyRx", "--exp", exp, "--patch_size", "16", "--test_round", str(r),
            "--pre_train", str(pre), "--alpha", str(alpha), "--code_state", state, "--epochs", EPOCHS,
            "--batch_size", "128", "--lr", "0.001", "--seed", str(seed), "--gpu", "0"]


jobs = [f"# FAN / IB-RFF + blind LO alignment, ManyRx {'EQUALIZED, stage 1 FAN only' if eq else 'non-equalized'}, "
        f"author protocol, 3 seeds ({'2026-11-09' if eq else '2026-11-08'})"]
for seed in SEEDS:
    for r in range(4):
        for arm in (("align",) if smoke else ("align", "none")):
            tag = f"{arm}_s{seed}_r{r}"
            L = lambda name: f"{LOGS}\\{tag}_{name}.log"
            steps = [step(L("FAN_CR"), arm, seed, r, "CR", 0, 0.0, "train_test"),
                     step(L("FAN_CRD"), arm, seed, r, "CRD", 0, 0.0, "only_test")]
            if not eq:
                steps += [step(L(f"IB_CR_a{ALPHA['CR'][r]}"), arm, seed, r, "CR", 1, ALPHA["CR"][r], "train_test"),
                          step(L(f"IB_CRD_a{ALPHA['CRD'][r]}"), arm, seed, r, "CRD", 1, ALPHA["CRD"][r], "train_test")]
            chain = {"cwd": r"D:\rffi\baselines\hook",
                     "env": {"PYTHONPATH": r"D:\rffi\baselines\_shims", "PYTHONUTF8": "1"}, "steps": steps}
            json.dump(chain, open(os.path.join(out, "chains", f"{PFX}_{tag}.json"), "w"), indent=1)
            jobs.append(f"{PFX}_{tag}\trun_chain.py {CHAINS}\\{PFX}_{tag}.json")
        if smoke:
            break
name = ("jobs_align_eq" if eq else "jobs_align") + ("_smoke" if smoke else ("" if eq else "_baselines"))
open(os.path.join(out, name + ".txt"), "w", newline="\n").write("\n".join(jobs) + "\n")
print(len(jobs) - 1, "chains")
