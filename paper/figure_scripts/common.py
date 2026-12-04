import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import math, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 8, "legend.fontsize": 7.5, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "axes.linewidth": 0.8, "font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans", "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
LS = 2 * math.cos(math.radians(15)); PHI = (1 + 5 ** .5) / 2
COL = {"A": "#1D9E75", "B": "#7F77DD", "C": "#D85A30", "D": "#888780"}
OUT = (PAPER + "figs/")
import re as _re
def panel_labels(fig):
    """in-figure titles -> bare panel labels (a), (b), ... placed above the left corner of each panel"""
    for ax in fig.axes:
        t = ax.get_title(); m = _re.match(r"\s*(\([a-z]\))", t)
        if m:
            ax.set_title(""); ax.set_title(m.group(1), loc="left", fontsize=9, fontweight="bold", pad=3)
def save(fig, name, labels=True, dpi=600):
    if labels: panel_labels(fig)
    fig.savefig(OUT + name + ".png", dpi=200); fig.savefig(OUT + name + ".pdf", dpi=dpi); plt.close(fig)
def draw_tiles(ax, tiles, lw=0.4, alpha=0.55, core=None, core_col="#A32D2D"):
    """tiles: list of (kind, pts). core: length of edges to highlight (e.g. 1.0)."""
    for k, pts in tiles:
        ax.add_patch(Polygon(pts, closed=True, fc=COL[k], ec="k", lw=lw, alpha=alpha))
        if core is not None:
            P = np.array(pts)
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                if abs(np.linalg.norm(b - a) - core) < 1e-3:
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=core_col, lw=1.1, solid_capstyle="round")
    ax.set_aspect("equal"); ax.axis("off")
def kind_by_sides(pts, lam):
    P = np.array(pts); L = sorted(np.linalg.norm(P - np.roll(P, -1, 0), axis=1))
    if len(P) == 4: return None
    s = sum(1 for x in L if abs(x - 1) < 0.02)
    return {0: "A", 1: "B", 2: "C", 3: "D"}[s]
