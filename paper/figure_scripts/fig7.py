import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, json, math, numpy as np
sys.path.insert(0, (PAPER + "mod")); sys.path.insert(0, (PAPER + "figure_scripts"))
from common import *
import hcss_mc as mc, op, tiling_mc as TM
LS = op.LS
# ===================== Figure 6: order parameter (data cached)
rows = json.load(open((PAPER + "figs/op_rows.json")))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(wspace=0.32))
mk = {"A": "^", "B": "s", "rows": "v", "hexlat": "D", "dodeca": "o", "approx2": "p"}
cl = {"ideal": "k", "T=0.04": "#185FA5", "T=0.08": "#D85A30"}
def draw(axx, small=False):
    xx = np.linspace(-1.1, 1.1, 10); axx.plot(xx, xx, c="0.6", lw=0.8, ls="--", zorder=0)
    seen = set()
    for (src, kind, eta, det, a, b) in rows:
        lab = None if (small or src in seen) else (src if src == "ideal" else r"$T^*=%s$" % src[2:]); seen.add(src)
        axx.plot(det, eta, mk[kind], mfc="none" if src == "ideal" else cl[src], mec=cl[src], ms=7 if src == "ideal" else 5, mew=1.0, label=lab, ls="none")
draw(ax[0])
ax[0].text(-0.93, -0.80, "A", fontsize=9); ax[0].text(0.80, 0.93, "B", fontsize=9)
ax[0].set_xlabel(r"$\det E$ (winding loops of the lift)"); ax[0].set_ylabel(r"$\eta$ (tile counts)")
ax[0].legend(frameon=False, loc="upper left", title="structures", title_fontsize=8.5); ax[0].set_title("(a)")
ax[0].set_xlim(-1.15, 1.15); ax[0].set_ylim(-1.15, 1.15)
ins = ax[0].inset_axes([0.56, 0.08, 0.40, 0.40]); draw(ins, small=True)
ins.set_xlim(-0.015, 0.09); ins.set_ylim(-0.015, 0.09); ins.tick_params(labelsize=7.5)
ins.text(0.058, 0.074, "hexlat,\nrows", fontsize=7.5, ha="right", va="center"); ins.text(0.003, 0.022, "3.12.12,\napprox.", fontsize=7.5)
A = np.linspace(0, 2.3, 300); Bv = np.linspace(0, 2.3, 300); AA, BB = np.meshgrid(A, Bv)
cs = ax[1].contour(AA, BB, AA ** 2 - BB ** 2, levels=[-1, -0.5, 0, 0.5, 1], colors="0.78", linewidths=0.7)
ax[1].clabel(cs, fmt=lambda v: rf"$\eta={v:g}$", fontsize=7.5, inline_spacing=2,
             manual=[(1.20, 1.56), (1.40, 1.57), (1.65, 1.65), (1.40, 1.20), (1.70, 1.37)])
pts = {"A": (0, 1, (0.08, 0.05)), "B": (2, math.sqrt(3), (0.02, -0.25)), "hexlat": (0.5359, 0.4641, (0.09, -0.04))}
for k, (x, y, d) in pts.items():
    ax[1].plot(x, y, mk[k], ms=8, mfc="w", mec="k"); ax[1].text(x + d[0], y + d[1], k, fontsize=8.5)
eps = [(2 - math.sqrt(3)) ** (2 * n) for n in (1, 2)]
ax[1].plot([0, 0], [eps[0], 0], "o-", c="#1D9E75", ms=5, lw=1.2)
ax[1].plot(0, 0, "*", ms=13, c="#EF9F27", mec="k", zorder=5)
ax[1].annotate("12-fold state, $E=0$", (0.02, 0.0), (0.45, 0.05), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.6))
ax[1].annotate("approximants\n" + r"$|\beta|=(2-\sqrt{3})^{2n}$", (0.0, eps[0]), (1.15, 0.26), fontsize=8.5,
               arrowprops=dict(arrowstyle="->", lw=0.6, color="#1D9E75"), color="#0F6E56")
ax[1].plot(0.29, 0.71, "P", ms=8, c="#7F77DD", mec="k")
ax[1].annotate("A$\\,|\\,$tiling after\nhomogenization", (0.29, 0.71), (0.22, 1.30), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.6))
ax[1].set_xlim(-0.05, 2.3); ax[1].set_ylim(-0.05, 2.05); ax[1].set_xlabel(r"$|\alpha|$ (charge 4)"); ax[1].set_ylabel(r"$|\beta|$ (charge 6)")
ax[1].set_title("(b)")
save(fig, "fig7")
print("fig06 done")
