import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, glob, math, json, numpy as np
sys.path.insert(0, (REPO + ""))
from common import *
import op
from scipy.spatial import Delaunay
lam, T, Pr = 1.93, 0.06, 0.735; tol_out = 0.10 + 2 * T / (Pr * lam); nb = 10
files = sorted(glob.glob("coex/snap_*.npz"))
prof, glob_ = [], []
for f in files:
    z = np.load(f); P, M = z["pos"], z["box"]
    o, (L, lf) = op.order_parameters(P, M, lam=lam, tol_in=0.06, tol_out=tol_out)
    pr = op.local_profiles(P, M, L, nbins=nb, lam=lam, tol_in=0.06, tol_out=tol_out)
    prof.append(pr["eta"]); glob_.append((int(f[-10:-4]), o["eta"], o.get("detE"), o.get("abs_alpha"), o.get("abs_beta"), o["n_defect_edges"], o["n_core_pairs_exact"] / len(P)))
json.dump(glob_, open("figs/coex_global.json", "w"), default=float)
for g in (glob_[0], glob_[len(glob_) // 2], glob_[-1]): print(g)
E = np.array(prof, float)
E = np.array([np.nanmean(E[max(0, i - 1): i + 2], axis=0) for i in range(len(E))])   # 3-snapshot moving average
print("eta profile start", np.round(E[0], 2)); print("eta profile end  ", np.round(E[-1], 2))
def draw(ax, f, title):
    z = np.load(f); P, M = z["pos"], z["box"]; Q, oid, _ = op._images(P, M); inv = np.linalg.inv(M); allp = []
    for t in Delaunay(Q).simplices:
        pts = Q[t]; c = pts.mean(0) @ inv.T
        if not (0 <= c[0] < 1 and 0 <= c[1] < 1): continue
        allp.append(pts); L = sorted(np.linalg.norm(pts - np.roll(pts, -1, 0), axis=1))
        cls = "".join("S" if r < lam - 0.06 else ("L" if r < lam + tol_out else "X") for r in L)
        k = {"LLL": "A", "SLL": "B"}.get(cls)
        ax.add_patch(Polygon(pts, closed=True, fc=COL[k] if k else "0.85", ec="0.4", lw=0.15, alpha=0.6))
    allp = np.vstack(allp); ax.set_xlim(allp[:, 0].min(), allp[:, 0].max()); ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
fig = plt.figure(figsize=(7.0, 4.2)); gs = fig.add_gridspec(2, 3, height_ratios=[0.62, 1.0], hspace=0.32, wspace=0.6)
draw(fig.add_subplot(gs[0, 0]), files[0], "(a) start: A | hexlat")
kmid = min(range(len(glob_)), key=lambda i: abs(glob_[i][0] - 2000)); draw(fig.add_subplot(gs[0, 1]), files[kmid], f"(b) {glob_[kmid][0]} sweeps")
draw(fig.add_subplot(gs[0, 2]), files[-1], f"(c) {glob_[-1][0]} sweeps")
ax = fig.add_subplot(gs[1, 0:2])
t = np.array([g[0] for g in glob_]) / 1000
im = ax.imshow(E.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, extent=[t[0], t[-1], 0, 1], interpolation="nearest")
cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.04); cb.ax.set_title(r"$\eta$", fontsize=9)
ax.set_xlabel(r"MC sweeps ($10^3$)"); ax.set_ylabel(r"$x/L_x$"); ax.set_title(r"(d) local $\eta(x,t)$: A slab ($\eta=-1$) dissolves")
ax = fig.add_subplot(gs[1, 2])
eta = np.array([g[1] for g in glob_]); ax.plot(t, eta, "-", c="k", lw=1.2, label=r"global $\eta$")
ax.plot(t, [g[2] for g in glob_], "--", c="#D85A30", lw=1.2, label=r"$\det E$")
ax.plot(t, [g[6] for g in glob_], ":", c="#185FA5", lw=1.5, label=r"$e/N\varepsilon$")
ax.set_ylim(-1.05, 0.9); ax.set_xlabel(r"MC sweeps ($10^3$)")
ax.legend(frameon=False, loc="lower right", fontsize=8); ax.set_title("(e) conserved")
save(fig, "fig09_coexistence")
print("fig09 done")
