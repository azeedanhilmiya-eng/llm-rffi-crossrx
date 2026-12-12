"""em_match.py (2026-12-08, experiment 99; user "改成一一指派再试"). Session-wise CFO anchors by clustering + one-to-one
assignment (experiment 98's EM let two devices collapse onto one CFO cluster when the waveform network confused them).

One session (unlabeled windows i, waveform log-probs lp_ic, CFO w_i, per-window spread s_i from cfo_shrink):
1. reliable windows: s_i <= 5 kHz.
2. 1-D clusters of the reliable CFOs: Gaussian KDE on a 0.1 kHz grid with bandwidth h = median s_i (reliable windows);
   local maxima are candidate centres; every reliable window joins its nearest centre within 3 h; a centre is kept if it
   has >= 0.25 N_rel / C members; at most C centres (largest first); centre = median CFO of its members.
3. one-to-one assignment cluster <-> device maximising  sum_k sum_{i in k} lp_{i, pi(k)}  subject to |centre_k - mu0_c| <= D
   (forbidden pairs get -1e9; scipy linear_sum_assignment); a device can be left unmatched.
4. score: lp + log L_c(w_i);  matched device: L_c = (1 - eps) N(w; centre, s_i^2) + eps / (2 W);
   unmatched device: experiment 93's drift box around mu0 (half-width D) with the same tail.
Returns the scores, the anchors (nan for unmatched) and the number of matched devices. numpy + scipy.
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 0.05
W_KHZ = 625.0
REL_KHZ = 5.0
_erf = np.vectorize(math.erf, otypes=[np.float64])


def clusters(w, s, n_cls):
    rel = s <= REL_KHZ
    if rel.sum() < 2 * n_cls:
        return np.zeros(0), [], rel
    wr = w[rel]
    h = float(np.median(s[rel]))
    grid = np.arange(wr.min() - 5 * h, wr.max() + 5 * h, 0.1)
    kde = np.zeros(len(grid))
    for chunk in np.array_split(wr, max(1, len(wr) // 2000)):
        kde += np.exp(-0.5 * ((grid[:, None] - chunk[None]) / h) ** 2).sum(1)
    pk = np.nonzero((kde[1:-1] > kde[:-2]) & (kde[1:-1] >= kde[2:]))[0] + 1
    cand = grid[pk]
    if len(cand) == 0:
        return np.zeros(0), [], rel
    ridx = np.nonzero(rel)[0]
    dist = np.abs(wr[:, None] - cand[None])
    near = dist.argmin(1)
    ok = dist[np.arange(len(wr)), near] <= 3 * h
    members = [ridx[(near == j) & ok] for j in range(len(cand))]
    keep = [j for j in range(len(cand)) if len(members[j]) >= 0.25 * rel.sum() / n_cls]
    keep = sorted(keep, key=lambda j: -len(members[j]))[:n_cls]
    centres = np.array([np.median(w[members[j]]) for j in keep])
    return centres, [members[j] for j in keep], rel


def match_score(lp, w, s, mu0, D, eps=EPS, W=W_KHZ, est_idx=None):
    n, C = lp.shape
    idx = np.arange(n) if est_idx is None else np.asarray(est_idx)
    cen, mem, _ = clusters(w[idx], s[idx], C)
    anchors = np.full(C, np.nan)
    if len(cen):
        S = np.array([[lp[idx][m, c].sum() for c in range(C)] for m in mem])
        bad = np.abs(cen[:, None] - mu0[None]) > D
        S[bad] = -1e9
        rows, cols = linear_sum_assignment(-S)
        for k, c in zip(rows, cols):
            if not bad[k, c]:
                anchors[c] = cen[k]
    u = w[:, None] - mu0[None]
    sq = s[:, None] * math.sqrt(2)
    box = np.maximum(0.5 * (_erf((u + D) / sq) - _erf((u - D) / sq)) / (2 * D), 1e-300)
    L = (1 - eps) * box + eps / (2 * W)
    for c in np.nonzero(~np.isnan(anchors))[0]:
        g = np.exp(-0.5 * ((w - anchors[c]) / s) ** 2) / (math.sqrt(2 * math.pi) * s)
        L[:, c] = (1 - eps) * g + eps / (2 * W)
    return lp + np.log(np.maximum(L, 1e-300)), anchors, int(np.sum(~np.isnan(anchors)))
