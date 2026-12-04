import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, json, glob, csv, math, numpy as np
sys.path.insert(0, (PAPER + "mod"))
from common import *
import op
from scipy.spatial import Delaunay
R = (REPO + "results11/coex_N1968/")
lam = 1.93; T = 0.06; Pr = 0.735; tol_out = 0.10 + 2.0 * T / (Pr * lam)
def tiles(f):
    z = np.load(f); P, M = z["pos"], z["box"]
    Q = np.vstack([P + i * M[:, 0] + j * M[:, 1] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    tri = Delaunay(Q); out = []
    for t in tri.simplices:
        p = Q[t]; c = p.mean(0)
        if not (0 <= c[0] < M[0, 0] and 0 <= c[1] < M[1, 1]): continue
        L = np.linalg.norm(p - np.roll(p, -1, 0), axis=1)
        if L.max() > lam + 0.45: k = "D"
        else: k = {0: "A", 1: "B"}.get(int((L < 1.45).sum()), "D")
        out.append((k, p))
    return out, M
def prof(f, nb=24):
    z = np.load(f); P, M = z["pos"], z["box"]
    o, (L, lf) = op.order_parameters(P, M, lam=lam, tol_in=0.06, tol_out=tol_out)
    return np.array(op.local_profiles(P, M, L, nbins=nb, lam=lam, tol_in=0.06, tol_out=tol_out)["eta"], float), o
fig = plt.figure(figsize=(7.0, 4.6)); gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.25], hspace=0.32, wspace=2.6)
snaps = [(R + "A_T0.06/snap_00001000.npz", r"$10^3$ sweeps"), (R + "A_T0.06_long/snap_00020000.npz", r"$2\times10^4$ sweeps"), (R + "A_T0.06_long/snap_00400000.npz", r"$4\times10^5$ sweeps")]
for k, (f, lab) in enumerate(snaps):
    ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2]); tl, M = tiles(f)
    for kk, p in tl: ax.add_patch(Polygon(p, closed=True, fc=COL[kk], ec="none", alpha=0.75 if kk != "D" else 0.35))
    ax.set_xlim(0, M[0, 0]); ax.set_ylim(0, M[1, 1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(%s)" % "abc"[k]); ax.set_xlabel(lab, labelpad=2)
ax = fig.add_subplot(gs[1, 0:3])
cols = ["#0C447C", "#378ADD", "#EF9F27", "#A32D2D"]
for c, (f, lab) in zip(cols, [(R + "A_T0.06/snap_00002000.npz", r"$2\times10^3$"), (R + "A_T0.06_long/snap_00020000.npz", r"$2\times10^4$"), (R + "A_T0.06_long/snap_00100000.npz", r"$10^5$"), (R + "A_T0.06_long/snap_00400000.npz", r"$4\times10^5$")]):
    e, o = prof(f); x = (np.arange(len(e)) + 0.5) / len(e)
    ax.plot(x, e, "o-", c=c, ms=3, lw=1.0, label=lab + " sweeps")
r = json.load(open(R + "op_long.json")); ser = list(r.values())[0]
ax.axhline(ser[-1]["eta"], c="k", ls="--", lw=0.8); ax.text(0.02, ser[-1]["eta"] + 0.05, r"global $\eta$", ha="left", fontsize=7.5)
ax.set_xlabel(r"$x/L_x$"); ax.set_ylabel(r"local $\eta$"); ax.set_ylim(-1.08, 0.85); ax.legend(frameon=False, ncol=2, loc="upper center", columnspacing=1.0, handlelength=1.5); ax.set_title("(d)")
ax = fig.add_subplot(gs[1, 3:6])
sw = np.array([int(s["snap"][5:13]) for s in ser]) / 1e5
ax.plot(sw, [s["eta"] for s in ser], "o", c="k", ms=4, label=r"global $\eta$ (tile counts)")
ax.plot(sw, [s["detE"] for s in ser], "x", c="#D85A30", ms=6, mew=1.2, label=r"$\det E$ (winding loops)")
ts = list(csv.DictReader(open(R + "A_T0.06_long/timeseries.csv")))
ax.plot([int(x["sweep"]) / 1e5 for x in ts], [-float(x["e_per_N"]) for x in ts], "-", c="#185FA5", lw=1.0, label=r"$-e/\varepsilon$ per particle")
ax.set_xlabel(r"Monte Carlo sweeps ($10^5$)"); ax.set_ylabel("conserved quantities"); ax.set_ylim(-0.46, -0.36); ax.legend(frameon=False, loc="upper right"); ax.set_title("(e)")
save(fig, "fig8")
print("eta", ser[0]["eta"], ser[-1]["eta"], "detE", ser[-1]["detE"])
