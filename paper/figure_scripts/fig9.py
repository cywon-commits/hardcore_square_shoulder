import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, math, pickle, numpy as np
sys.path.insert(0, (REPO + "")); sys.path.insert(0, (PAPER + "figure_scripts"))
from common import *
from matplotlib.patches import Circle, Rectangle
import importlib, burgers as BG; importlib.reload(BG)
import op, burgers_analysis as BA
from scipy.spatial import Delaunay
lam, Pr = 1.93, 0.735
_d = np.load((REPO + "results11/melt_N2300/T0.120_dodeca/snap_00360000.npz")); P, M = _d["pos"], _d["box"]; T = 0.12; tol_out = 0.10 + 2 * T / (Pr * lam)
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
WANT = 'n=1'
for i in range(len(D)):
    for j in range(i + 1, len(D)):
        if np.all(D[i]["b"] + D[j]["b"] == 0) and BA.classify(D[i]["b"]) == WANT:
            d = np.linalg.norm(C[i] - C[j]); mid = (C[i] + C[j]) / 2; fm = mid @ inv.T
            if min(fm.min(), 1 - fm.max()) > 0.12 and (best is None or d < best[0]): best = (d, i, j)
_, i0, j0 = best; mid = (C[i0] + C[j0]) / 2; HW = 4.2
fig = plt.figure(figsize=(7.0, 5.2)); gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1], hspace=0.32, wspace=2.6); gt = gs[0, :].subgridspec(1, 3, width_ratios=[1.75, 1.15, 0.95], wspace=0.45)
# (a) whole box
ax = fig.add_subplot(gt[0])
cellc = lambda c: 0 <= (c @ inv.T)[0] < 1 and 0 <= (c @ inv.T)[1] < 1
draw_tiles_region(ax, cellc, lw=0.08, alpha=0.35)
for f in D: draw_face(ax, f, lw=1.0, alpha=0.75)
allp = np.array([Q[t].mean(0) for t in tri if cellc(Q[t].mean(0))])
ax.add_patch(Rectangle(mid - HW, 2 * HW, 2 * HW, fill=False, ec="k", lw=1.0, ls="--", zorder=6))
ax.set_xlim(allp[:, 0].min() - 1, allp[:, 0].max() + 1); ax.set_ylim(allp[:, 1].min() - 1, allp[:, 1].max() + 1)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("(a)")
# (b) zoom on one bound pair: colour by the FACE structure of the shoulder-bond graph (not by thermal tile classification)
ax = fig.add_subplot(gt[1])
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
ax.set_xlim(mid[0] - HW, mid[0] + HW); ax.set_ylim(mid[1] - HW, mid[1] + HW); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(b)")
# (c) Burgers vectors
ax = fig.add_subplot(gt[2])
x = np.logspace(-1.2, 0.4, 50); ax.plot(x, 1 / x, c="0.6", ls="--", lw=0.9)
counts = {0: 190, 1: 4014, 2: 6786, 3: 181}
for n, cnt in counts.items():
    bp_, bq = (2 * math.sin(math.pi / 12)) ** n, (2 * math.sin(5 * math.pi / 12)) ** n
    ax.scatter([bp_], [bq], s=10 + 0.045 * cnt, c=CLS[f"n={n}"], edgecolors="k", lw=0.5, zorder=3, alpha=0.85)
    ax.text(bp_ * (1.85 if n == 2 else 1.45 if n == 1 else 1.3), bq, rf"$n={n}$" + f"\n{cnt}", fontsize=7.5, va="center", ha="left")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 4.0); ax.set_ylim(0.7, 20)
ax.set_xlabel(r"$|b^\parallel|$ (edge units)"); ax.set_ylabel(r"$|b^\perp|$"); ax.set_title("(c)")
# (d)-(f) temperature dependence, two system sizes
import json, collections
def load(bf, mf):
    o = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in json.load(open(bf)):
        k = r['run'].split('/')[-1]; o[k]['dens'].append(r['defects_per_N']); o[k]['nd'].append(r['defects_per_N'] * r['N'])
        if r['defects_per_N'] > 0: o[k]['pair'].append(r['frac_paired'])
    for r in json.load(open(mf)): o[r['run'].split('/')[-1]]['g12'].append(r['g12_r10'])
    return o
R10 = (REPO + 'results10/')
S = {931: load(R10 + 'burgers_melt10.json', R10 + 'melting_melt10.json'), 2300: load((REPO + 'results11/melt_N2300/burgers_2300.json'), (REPO + 'results11/melt_N2300/melting_2300.json'))}
STY = {('dodeca', 931): dict(marker='s', mfc='w', ls='--', c=COL['A'], label=r'3.12.12, $N=931$'), ('dodeca', 2300): dict(marker='s', ls='-', c=COL['A'], label=r'3.12.12, $N=2299$'),
       ('hexlat', 931): dict(marker='o', mfc='w', ls='--', c=COL['B'], label=r'hexlat, $N=936$'), ('hexlat', 2300): dict(marker='o', ls='-', c=COL['B'], label=r'hexlat, $N=2109$')}
def series(n, kind, q, minnd=0):
    o = S[n]; ks = sorted(k for k in o if k.endswith(kind))
    ks = [k for k in ks if np.mean(o[k]['nd']) >= minnd and o[k][q]]
    return [float(k[1:6]) for k in ks], [np.mean(o[k][q]) for k in ks]
axs = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
for (kind, n), st in STY.items():
    x, y = series(n, kind, 'dens'); axs[0].semilogy(x, y, ms=4, lw=0.9, **st)
    x, y = series(n, kind, 'pair', minnd=15); axs[1].plot(x, y, ms=4, lw=0.9, **st)
    x, y = series(n, kind, 'g12'); axs[2].plot(x, y, ms=4, lw=0.9, **st)
for a, yl, t in zip(axs, ['defects per particle', 'paired fraction', r'$g_{12}(r=10)$'], ['(d)', '(e)', '(f)']):
    a.axvspan(0.12, 0.13, color="#EF9F27", alpha=0.2, lw=0); a.set_xlabel(r"$T^*$"); a.set_ylabel(yl); a.set_title(t); a.set_xticks([0.10, 0.12, 0.14])
axs[1].set_ylim(0, 1); axs[2].set_ylim(-0.03, 0.75)
axs[1].legend(loc="upper right", fontsize=6.5, frameon=False, handlelength=2.4, borderaxespad=0.1)
save(fig, "fig9")
print("defects", len(D), "zoom pair classes", BA.classify(D[i0]["b"]), BA.classify(D[j0]["b"]), "separation %.2f" % best[0], [D[i0]['ntri'], D[j0]['ntri']])
import collections as _c; print(_c.Counter(BA.classify(f["b"]) for f in D))
