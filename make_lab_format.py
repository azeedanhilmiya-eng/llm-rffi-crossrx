"""Convert the official WiSig pickle into the per-(receiver, day) files read by the IB-RFF / WaveMLP / ASKNet code
(2026-11-08; those repos load <root>/<Subset>/<non_equalized|equalized>/date<d>/rx_<rx>_data.pkl, a dict whose
'data'[tx_index] is an (N, 256, 2) array, then keep the first 100 signals per transmitter).
Transmitters keep the official tx_list order (their order is not documented; checked afterwards by evaluating their
released weights), days are the official capture_date_list order (date1 = 2021_03_01), arrays keep the official dtype.
usage: python make_lab_format.py ManyRx.pkl OUT_ROOT [Subset]
"""
import os
import pickle
import sys

ds = pickle.load(open(sys.argv[1], "rb"))
root, subset = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "ManyRx")
print("tx", list(ds["tx_list"]))
print("days", list(ds["capture_date_list"]), "equalized_list", list(ds["equalized_list"]))
for ei, eq in enumerate(ds["equalized_list"]):
    tag = "equalized" if int(eq) == 1 else "non_equalized"
    for d in range(len(ds["capture_date_list"])):
        out = os.path.join(root, subset, tag, f"date{d + 1}")
        os.makedirs(out, exist_ok=True)
        for ri, rx in enumerate(ds["rx_list"]):
            arrs = [ds["data"][ti][ri][d][ei] for ti in range(len(ds["tx_list"]))]
            with open(os.path.join(out, f"rx_{rx}_data.pkl"), "wb") as f:
                pickle.dump({"data": arrs, "tx_list": list(ds["tx_list"]), "rx": rx,
                             "capture_date": ds["capture_date_list"][d], "equalized": int(eq)}, f, protocol=4)
        print(tag, f"date{d + 1}", "done", flush=True)
print("CONVERT DONE")
