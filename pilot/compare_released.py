"""Compare our evaluation of the released IB-RFF / WaveMLP weights (on our regenerated WiSig files) with the
accuracies in the authors' own logs / README (2026-11-08). An exact match means our data files equal theirs.
usage: python3 compare_released.py LOG_DIR
"""
import glob
import os
import re
import sys

d = sys.argv[1]
# from IB-RFF/logs (stage1 = FAN without IB; stage2 = IB fine-tuning with the per-round alpha of run_all.sh)
THEIRS = {
    "ib_stage1_CR": [0.9066, 0.8555, 0.9280, 0.8971],
    "ib_stage2_CR": [0.9344, 0.8584, 0.9303, 0.9041],
    "ib_stage2_CRD": [0.9115, 0.8786, 0.9215, 0.8559],
}
README_MEAN = {"wavemlp_CRD": 0.8868}


def acc(path):
    m = re.findall(r"Test Accuracy: ([0-9.]+)", open(path, encoding="utf-8", errors="replace").read())
    return float(m[-1]) if m else None


rows = {}
for f in sorted(glob.glob(os.path.join(d, "*.log"))):
    name = os.path.basename(f)[:-4]
    key = re.sub(r"_r\d.*$", "", name)
    r = int(re.search(r"_r(\d)", name).group(1))
    rows.setdefault(key, {})[r] = acc(f)
for key, v in rows.items():
    ours = [v.get(r) for r in range(4)]
    line = f"{key:15s} ours " + " ".join(f"{x:.4f}" if x is not None else "  fail" for x in ours)
    if None not in ours:
        line += f" | mean {sum(ours) / 4:.4f}"
    if key in THEIRS:
        line += " | theirs " + " ".join(f"{x:.4f}" for x in THEIRS[key]) + f" | mean {sum(THEIRS[key]) / 4:.4f}"
    if key in README_MEAN:
        line += f" | README mean {README_MEAN[key]:.4f}"
    print(line)
