import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
from common import *
# ---------------- Figure 1: tile alphabet drawn as particle contacts + classification map
from matplotlib.patches import Circle
fig = plt.figure(figsize=(7.0, 5.9))
gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 2.2], hspace=0.22)
lam = LS
def tri(a, b, c):
    x = (a*a + c*c - b*b) / (2*a); y = math.sqrt(max(c*c - x*x, 0)); return [(0, 0), (a, 0), (x, y)]
specs = [("A", tri(lam, lam, lam), r"A $(\lambda,\lambda,\lambda)$" + "\n0 core edges"),
         ("B", tri(1, lam, lam), r"B $(1,\lambda,\lambda)$" + "\n1 core edge"),
         ("C", tri(lam, 1, 1), r"C $(1,1,\lambda)$" + "\n2 core edges"),
         ("D", tri(1, 1, 1), r"D $(1,1,1)$" + "\n3 core edges")]
RMAX = max((np.array(p).max(0) - np.array(p).min(0)).max() for _, p, _ in specs) / 2 + lam / 2 + 0.05
for i, (k, pts, lab) in enumerate(specs):
    ax = fig.add_subplot(gs[0, i])
    P = np.array(pts)
    for p in P:   # soft shoulder (diameter lambda) and hard core (diameter 1 = sigma)
        ax.add_patch(Circle(p, lam / 2, fc="#EF9F27", ec="#BA7517", lw=0.6, ls="--", alpha=0.18, zorder=1))
    draw_tiles(ax, [(k, pts)], lw=0.6, alpha=0.75, core=1.0)
    for p in P:
        ax.add_patch(Circle(p, 0.5, fc="0.25", ec="k", lw=0.5, alpha=0.55, zorder=3))
    lo = P.min(0) - lam / 2 - 0.05; hi = P.max(0) + lam / 2 + 0.05
    cx = (lo[0] + hi[0]) / 2; cy = (lo[1] + hi[1]) / 2; r = RMAX      # common scale for all four panels
    ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy - r, cy + r)
    ax.set_title(lab, fontsize=8.5)
# legend for the particle picture
hcore = plt.Line2D([], [], ls="none", marker="o", ms=7, mfc="0.25", mec="k", alpha=0.6)
hsh = plt.Line2D([], [], ls="none", marker="o", ms=11, mfc="#EF9F27", mec="#BA7517", alpha=0.35)
hS = plt.Line2D([], [], c="#A32D2D", lw=1.6)
fig.legend([hcore, hsh, hS], [r"hard core ($\sigma=1$)", r"soft shoulder ($\lambda\sigma$, here $\lambda^*$)",
           r"core contact: cost $\varepsilon$"],
           loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=8.8, frameon=False)
ax = fig.add_subplot(gs[1, :])
thr = [(math.sqrt(2), r"$\sqrt{2}$" + "\nC–C"), (PHI, r"$\varphi$" + "\nB–C"), (math.sqrt(3), r"$\sqrt{3}$" + "\nD–D"), (LS, r"$2\cos15°$" + "\nA–C")]
for x, t in thr:
    ax.axvline(x, ls=":", c="0.5", lw=0.8); ax.text(x, 4.62, t, ha="center", va="bottom", fontsize=8.5)
rows = {"C+D  (rhombus $\\alpha_C$)": 4, "B+C, A+B+C": 3, "A+B  (thin rhombus $\\alpha_B$)": 2, "pure B": 1}
for name, y in rows.items():
    ax.axhline(y, c="0.85", lw=0.6, zorder=0); ax.text(1.005, y + 0.18, name, fontsize=8.5)
lC = lambda a: 2 * math.sin(math.radians(a / 2)); lB = lambda a: 1 / (2 * math.sin(math.radians(a / 2)))
ok = dict(marker="o", ms=7, mfc="#1D9E75", mec="k", mew=0.5, ls="none")
bad = dict(marker="o", ms=5, mfc="0.75", mec="0.4", mew=0.5, ls="none")
xx = dict(marker="x", ms=6, mec="#A32D2D", mew=1.4, ls="none")
for a in (72, 75): ax.plot(lC(a), 4, **bad)
for a, s in ((80, "18"), (90, "12")): ax.plot(lC(a), 4, **ok); ax.text(lC(a), 4.25, s, ha="center", fontsize=8.5, weight="bold")
for x, s in ((PHI, "10"), (LS, "12")): ax.plot(x, 3, **ok); ax.text(x, 3.25, s, ha="center", fontsize=8.5, weight="bold")
for a in (51.43, 50, 48, 45, 42.86, 40, 37.5, 36, 34.29, 33.33, 32.73): ax.plot(lB(a), 2, **bad)
ax.plot(LS, 2, **ok); ax.text(LS, 2.25, "12", ha="center", fontsize=8.5, weight="bold")
for a in (51.43, 45, 40, 36, 32.73, 30): ax.plot(lB(a), 1, **xx)
ax.set_xlim(1.0, 2.0); ax.set_ylim(0.5, 4.6); ax.set_yticks([]); ax.set_xlabel(r"shoulder width $\lambda/\sigma$")
h = [plt.Line2D([], [], **ok), plt.Line2D([], [], **bad), plt.Line2D([], [], **xx)]
ax.legend(h, ["passes the lift test; explicit flip", "angle-commensurate; fails the lift test", "ruled out (single-rhombus manifold)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.5, frameon=False)
fig.text(0.07, 0.955, "(a)", fontsize=9, fontweight="bold"); fig.text(0.07, 0.60, "(b)", fontsize=9, fontweight="bold")
save(fig, "fig1", labels=False)

