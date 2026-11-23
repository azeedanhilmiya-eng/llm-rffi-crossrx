"""Fresh packets for evaluation only (2026-11-21, user: "可以用"): packets 101-200 of every (transmitter, receiver,
day) cell of WiSig ManyRx non-equalized. The authors' protocol keeps only the first 100 of each cell
(utils/load_data.load_single_dataset: np.transpose(data['data'][tx], (0, 2, 1))[:100]); since the switch to that
protocol (2026-11-08) no model, diagnosis or design decision has used the remaining packets (the 11-03..11-08
Han21-protocol pilots with IQNet used whole cells, but none of those models or conclusions enters this check). They
are used here ONLY to re-check, on packets that did not influence the choice of the threshold / fusion rule, the
zero-cost routing gain behind the design of 方案设计_11-21; they enter no headline number and no training. They come
from the SAME receivers and capture sessions as the protocol test packets: a packet-level replication, not new
receivers.

load_unit() replicates load_single_dataset step by step except the slice; check_replica() asserts that the replica
with [0:100] is bit-identical (same dtype, same values, same labels) to the authors' function, and that no fresh
packet repeats a protocol packet bit for bit.
snr0() = bad_pkts.py's L-STF periodicity SNR (samples 20..199; CFO phase from the same pairs (m, m+20),
m = 40..199 vs 20..179), in float64. It is a power ratio, so the authors' per-packet power normalisation does not
change it (only degenerate all-but-zero packets, below -70 dB, can differ through the 1e-12 floors).
Needs the authors' IB-RFF code directory on sys.path (utils.load_data).
"""
import os
import pickle

import numpy as np

TX = 10


def _ld():
    from utils import load_data   # the authors' module
    return load_data


def unit_file(rx_index, day, dataset="ManyRx", is_eq="non_equalized"):
    """the path load_single_dataset opens (same construction)"""
    ld = _ld()
    names = ld.rx_indexes_of_manyrx if dataset == "ManyRx" else ld.rx_indexes_of_manysig
    return os.path.join(ld.current_dir, '..', 'dataset', f'{dataset}/{is_eq}', f'date{day}/rx_{names[rx_index]}_data.pkl')


def load_unit(rx_index, day, lo, hi, tx_num=TX, dataset="ManyRx"):
    """as load_single_dataset(dataset, rx_index, day, tx_num, "non_equalized") but packets [lo:hi) of every
    transmitter. Returns x (N, 2, 256) power-normalised by the authors' preprocessing, y (N,) labels, k (N,) index of
    the packet inside its (tx, rx, day) cell. (2026-11-21 21:xx: dataset parameter added for ManySig.)"""
    ld = _ld()
    with open(unit_file(rx_index, day, dataset), 'rb') as f:
        data = pickle.load(f)
    x_list, y_list, k_list = [], [], []
    for tx_index in range(tx_num):
        tx_data = data['data'][tx_index]
        sel = np.transpose(tx_data, (0, 2, 1))[lo:hi]
        x_list.append(sel)
        y_list.extend([tx_index] * sel.shape[0])
        k_list.append(np.arange(lo, lo + sel.shape[0]))
    x = np.concatenate(x_list, axis=0)
    x = ld.preprocessing(x)
    return x, np.array(y_list), np.concatenate(k_list)


def check_replica(rx_index, day, tx_num=TX, dataset="ManyRx"):
    """the replica with [0:100] equals the authors' loader bit for bit; no packet of [100:200] equals a protocol
    packet. Returns (n protocol packets, n fresh packets)."""
    ld = _ld()
    x0, y0 = ld.load_single_dataset(dataset, rx_index, day, tx_num, "non_equalized")
    x1, y1, k1 = load_unit(rx_index, day, 0, 100, tx_num, dataset)
    assert x0.dtype == x1.dtype and x0.shape == x1.shape, (rx_index, day, x0.dtype, x1.dtype, x0.shape, x1.shape)
    assert np.array_equal(x0, x1) and np.array_equal(y0, y1), f"replica differs from load_single_dataset ({rx_index}, {day})"
    xf, yf, kf = load_unit(rx_index, day, 100, 200, tx_num, dataset)
    old = {r.tobytes() for r in np.ascontiguousarray(x1)}
    dup = sum(r.tobytes() in old for r in np.ascontiguousarray(xf))
    assert dup == 0, f"{dup} fresh packets repeat protocol packets ({rx_index}, {day})"
    assert kf.min(initial=100) >= 100 and k1.max(initial=0) < 100
    return len(y1), len(yf)


def cell_index(unit, y):
    """index of every packet inside its (unit, tx) cell, for arrays ordered unit by unit and tx by tx (as the authors'
    loader concatenates them); asserts that every cell is one contiguous block"""
    key = np.asarray(unit, np.int64) * 16 + np.asarray(y, np.int64)
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    assert len(np.unique(key)) == len(starts), "cells are not contiguous"
    return np.arange(len(key)) - np.repeat(starts, np.diff(np.r_[starts, len(key)]))


def snr0(x):
    """L-STF periodicity SNR in dB per packet (bad_pkts.py's snr0, float64); x (N, 2, 256)"""
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    ph = np.angle((z[:, 40:200] * np.conj(z[:, 20:180])).sum(1))
    r = z[:, 40:200] - np.exp(1j * ph)[:, None] * z[:, 20:180]
    noise = (np.abs(r) ** 2).mean(1) / 2
    pw = (np.abs(z[:, 20:200]) ** 2).mean(1)
    return 10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12))
