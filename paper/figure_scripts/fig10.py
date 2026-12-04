import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, math, pickle, numpy as np
sys.path.insert(0, (REPO + ""))
from common import *
from matplotlib.patches import Circle, Rectangle
import importlib, burgers as BG; importlib.reload(BG)
import op, burgers_analysis as BA
from scipy.spatial import Delaunay
lam, Pr = 1.93, 0.735
snaps = pickle.load(open("figs/defect_snaps.pkl", "rb"))
P, M = snaps[0.12]; T = 0.12; tol_out = 0.10 + 2 * T / (Pr * lam)
F = BG.faces(P, M, lam, 0.06, tol_out, with_geometry=True)
D = [f for f in F if np.any(f["b"] != 0)]
CLS = {"n=1": "#A32D2D", "n=2": "#185FA5", "n=0": "k", "n=3": "#EF9F27"}
def colour(b): return CLS.get(BA.classify(b), "0.2")
Q, oid, _ = op._images(P, M); inv = np.linalg.inv(M)
tri = Delaunay(Q).simplices
def tile_kind(pts):
    L = sorted(np.linalg.norm(pts - np.roll(pts, -1, 0), axis=1))
    cls = "".join("S" if r < lam - 0.06 else ("L" if r < lam + tol_out else "X") for r in L)
    return {"LLL": "A", "SLL": "B"}.get(cls)
def draw_tiles_region(ax, keep, lw=0.15, alpha=0.45):
    for t in tri:
        pts = Q[t]; c = pts.mean(0)
        if not keep(c): continue
        k = tile_kind(pts)
        ax.add_patch(Polygon(pts, closed=True, fc=COL[k] if k else "0.88", ec="0.55", lw=lw, alpha=alpha, zorder=1))
def draw_face(ax, f, lw=1.6, alpha=0.55, z=3):
    col = colour(f["b"])
    for tp in f["tris"]:
        ax.add_patch(Polygon(tp, closed=True, fc=col, ec="none", alpha=alpha, zorder=z))
    for (a, b, k) in f["edges"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], c=col, lw=lw, zorder=z + 1, solid_capstyle="round")
# choose a bound pair for the zoom: nearest defects with cancelling Burgers vectors, away from the box edge
C = np.array([f["c"] for f in D]); best = None
for i in range(len(D)):
    for j in range(i + 1, len(D)):
        if np.all(D[i]["b"] + D[j]["b"] == 0):
            d = np.linalg.norm(C[i] - C[j]); mid = (C[i] + C[j]) / 2; fm = mid @ inv.T
            if min(fm.min(), 1 - fm.max()) > 0.12 and (best is None or d < best[0]): best = (d, i, j)
_, i0, j0 = best; mid = (C[i0] + C[j0]) / 2; HW = 4.2
fig = plt.figure(figsize=(7.0, 6.3)); gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1], hspace=0.36, wspace=1.7)
# (a) whole box
ax = fig.add_subplot(gs[0, 0:2])
cellc = lambda c: 0 <= (c @ inv.T)[0] < 1 and 0 <= (c @ inv.T)[1] < 1
draw_tiles_region(ax, cellc, lw=0.08, alpha=0.35)
for f in D: draw_face(ax, f, lw=1.0, alpha=0.75)
allp = np.array([Q[t].mean(0) for t in tri if cellc(Q[t].mean(0))])
ax.add_patch(Rectangle(mid - HW, 2 * HW, 2 * HW, fill=False, ec="k", lw=1.0, ls="--", zorder=6))
ax.set_xlim(allp[:, 0].min() - 1, allp[:, 0].max() + 1); ax.set_ylim(allp[:, 1].min() - 1, allp[:, 1].max() + 1)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(r"(a) defect faces, $T^*=0.12$")
# (b) zoom on one bound pair: colour by the FACE structure of the shoulder-bond graph (not by thermal tile classification)
ax = fig.add_subplot(gs[0, 2:4])
inwin = lambda c: abs(c[0] - mid[0]) < HW + 1.5 and abs(c[1] - mid[1]) < HW + 1.5
for f in F:
    if not inwin(f["c"]): continue
    defect = np.any(f["b"] != 0)
    if defect: fc, al = colour(f["b"]), 0.45
    elif f["ntri"] == 1: fc, al = COL["A"], 0.45
    elif f["ntri"] == 2 and len(f["edges"]) == 4: fc, al = COL["B"], 0.45
    else: fc, al = "0.85", 0.6
    for tp in f["tris"]: ax.add_patch(Polygon(tp, closed=True, fc=fc, ec="none", alpha=al, zorder=1))
    for (a, b, k) in f["edges"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], c=colour(f["b"]) if defect else "0.35", lw=2.2 if defect else 0.5, zorder=3 if defect else 2)
pts_w = np.array([q for q in Q if inwin(q)])
for q in pts_w: ax.add_patch(Circle(q, 0.5, fc="0.3", ec="k", lw=0.3, alpha=0.25, zorder=5))
from scipy.spatial import cKDTree
tr = cKDTree(pts_w)
for a, b in tr.query_pairs(lam - 0.06):
    ax.plot([pts_w[a][0], pts_w[b][0]], [pts_w[a][1], pts_w[b][1]], c="#A32D2D", lw=0.9, ls=":", zorder=4)
for idx in (i0, j0):
    f = D[idx]; bp = BG.par(f["b"]) * lam * 1.6
    ax.annotate("", xy=(f["c"][0] + bp.real, f["c"][1] + bp.imag), xytext=(f["c"][0], f["c"][1]),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="k", mutation_scale=11), zorder=8)
    out = (f["c"] - mid); out = out / (np.linalg.norm(out) + 1e-9)
    lp = f["c"] + 2.0 * out + np.array([0.0, 0.0])
    ax.text(lp[0], lp[1], f"$n=1$ face\n{f['ntri']} triangles", ha="center", va="center", fontsize=7.5, zorder=9,
            bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.85))
ax.set_xlim(mid[0] - HW, mid[0] + HW); ax.set_ylim(mid[1] - HW, mid[1] + HW); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(b) a bound pair (zoom)")
# (c) Burgers vectors
ax = fig.add_subplot(gs[0, 4:6])
x = np.logspace(-1.2, 0.4, 50); ax.plot(x, 1 / x, c="0.6", ls="--", lw=0.9); ax.text(0.09, 1.05, "dashed:\nunits", fontsize=8, color="0.35")
counts = {0: 88, 1: 1637, 2: 2970, 3: 93}
for n, cnt in counts.items():
    bp_, bq = (2 * math.sin(math.pi / 12)) ** n, (2 * math.sin(5 * math.pi / 12)) ** n
    ax.scatter([bp_], [bq], s=10 + 0.10 * cnt, c=CLS[f"n={n}"], edgecolors="k", lw=0.5, zorder=3, alpha=0.85)
    ax.text(bp_ / 1.35 if n == 2 else bp_ * 1.35, bq, rf"$n={n}$" + f"\n{cnt}", fontsize=7.5, va="center", ha="right" if n == 2 else "left")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 4.0); ax.set_ylim(0.7, 20)
ax.set_xlabel(r"$|b^\parallel|$ (edge units)"); ax.set_ylabel(r"$|b^\perp|$"); ax.set_title(r"(c) $\zeta^k(1-\zeta)^n$")
# (d), (e) temperature dependence
Ts = [0.100, 0.110, 0.120, 0.125, 0.130, 0.135, 0.140, 0.150]
dH = [0.0017, 0.0092, 0.0581, 0.1107, 0.1192, 0.1306, 0.1231, 0.1274]; dD = [0.0021, 0.0026, 0.0251, 0.0883, 0.1023, 0.1231, 0.1381, 0.1233]
pH = [0.60, 0.72, 0.32, 0.11, 0.04, 0.08, 0.07, 0.09]; pD = [0.11, 0.80, 0.29, 0.14, 0.12, 0.07, 0.07, 0.06]
gT_H = [0.100, 0.110, 0.120, 0.125]; gH = [0.648, 0.558, 0.175, 0.009]; gT_D = [0.100, 0.110, 0.120, 0.125, 0.130]; gD = [0.662, 0.604, 0.450, 0.077, 0.059]
ax = fig.add_subplot(gs[1, 0:3])
ax.semilogy(Ts, dH, "o-", c="#7F77DD", label="hexlat start"); ax.semilogy(Ts, dD, "s-", c="#1D9E75", label="3.12.12 start")
ax.axvspan(0.115, 0.125, color="#EF9F27", alpha=0.2, lw=0); ax.text(0.1165, 0.0012, "melting", fontsize=8, rotation=90)
ax.set_xlabel(r"$T^*$"); ax.set_ylabel("defects per particle"); ax.legend(loc="lower right", fontsize=8, frameon=False); ax.set_title("(d) defect density")
ax = fig.add_subplot(gs[1, 3:6])
ax.plot(Ts[2:], pH[2:], "o-", c="#7F77DD", label="bound fraction, hexlat"); ax.plot(Ts[2:], pD[2:], "s-", c="#1D9E75", label="bound fraction, 3.12.12")
ax.plot(Ts[:2], pH[:2], "o", mfc="w", c="#7F77DD"); ax.plot(Ts[:2], pD[:2], "s", mfc="w", c="#1D9E75")
ax.plot(gT_H, gH, "o--", c="0.35", ms=4, label=r"$g_{12}(10)$, hexlat"); ax.plot(gT_D, gD, "s--", c="0.6", ms=4, label=r"$g_{12}(10)$, 3.12.12")
ax.axvspan(0.115, 0.125, color="#EF9F27", alpha=0.2, lw=0)
ax.set_ylim(-0.03, 1.0); ax.set_xlabel(r"$T^*$"); ax.set_ylabel("fraction / correlation"); ax.legend(loc="upper right", fontsize=7.5, frameon=False)
ax.set_title("(e) unbinding and loss of order")
save(fig, "fig10_defects")
print("defects", len(D), "zoom pair classes", BA.classify(D[i0]["b"]), BA.classify(D[j0]["b"]), "separation %.2f" % best[0])
