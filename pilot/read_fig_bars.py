"""Bar values of one subplot (read-only). Axis: thin vertical grid lines give y(1.0) (their top) and y(0) (their bottom).
Each coloured filled path holds the bars of one method; its points are clustered by x (gap > 5 pt = new bar); a bar's value
= (y0 - min y) / (y0 - y1).  usage: figbars3.py pdf page x0 y0 x1 y1"""
import sys, fitz
from collections import Counter
pdf, page = sys.argv[1], int(sys.argv[2])
X0, Y0, X1, Y1 = map(float, sys.argv[3:7])
p = fitz.open(pdf)[page - 1]
tops, bots, paths = Counter(), Counter(), []
for dr in p.get_drawings():
    r = dr["rect"]
    if not (X0 <= r.x0 and r.x1 <= X1 and Y0 <= r.y0 and r.y1 <= Y1):
        continue
    f = dr.get("fill")
    if r.width < 0.5 and r.height > 20:
        tops[round(r.y0, 2)] += 1
        bots[round(r.y1, 2)] += 1
    if dr.get("type") in ("f", "fs") and f and not (abs(f[0] - f[1]) < 0.03 and abs(f[1] - f[2]) < 0.03):
        pts = []
        for it in dr["items"]:
            for q in it[1:]:
                if isinstance(q, fitz.Point):
                    pts.append((q.x, q.y))
                elif isinstance(q, fitz.Rect):
                    pts += [(q.x0, q.y0), (q.x1, q.y1)]
                elif isinstance(q, fitz.Quad):
                    pts += [(v.x, v.y) for v in (q.ul, q.ur, q.ll, q.lr)]
        paths.append((tuple(round(c, 2) for c in f), pts))
ytop, ybot = tops.most_common(1)[0][0], bots.most_common(1)[0][0]
print(f"axis: y(1) = {ytop}, y(0) = {ybot}")
for col, pts in paths:
    if not pts:
        continue
    pts.sort()
    groups, cur = [], [pts[0]]
    for q in pts[1:]:
        if q[0] - cur[-1][0] > 5:
            groups.append(cur)
            cur = [q]
        else:
            cur.append(q)
    groups.append(cur)
    vals = [((min(x for x, _ in g) + max(x for x, _ in g)) / 2, (ybot - min(y for _, y in g)) / (ybot - ytop)) for g in groups]
    vals = [(x, v) for x, v in vals if v > 0.01]
    print(col, " ".join(f"{v:.3f}@{x:.0f}" for x, v in vals))
