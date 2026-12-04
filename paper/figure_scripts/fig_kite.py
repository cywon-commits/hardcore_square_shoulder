import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import math, numpy as np
from common import *
from matplotlib.patches import Circle
LS = 2 * math.cos(math.radians(15)); lam = LS
hA = math.sqrt(3) / 2 * lam; hC = math.sqrt(1 - lam * lam / 4)
P0, P1 = np.array([0.0, 0.0]), np.array([lam, 0.0]); Ta = np.array([lam / 2, hA]); Tc = np.array([lam / 2, -hC])
print("kite diagonal |Ta - Tc| =", round(np.linalg.norm(Ta - Tc), 6), " lambda* =", round(lam, 6))
def disks(ax, pts):
    for p in pts:
        ax.add_patch(Circle(p, lam / 2, fc="#EF9F27", ec="#BA7517", lw=0.5, ls="--", alpha=0.13, zorder=1))
        ax.add_patch(Circle(p, 0.5, fc="0.35", ec="k", lw=0.5, alpha=0.30, zorder=4))
def seg(ax, a, b, core):
    ax.plot([a[0], b[0]], [a[1], b[1]], c="#A32D2D" if core else "k", lw=2.0 if core else 0.9, zorder=3)
a30 = math.radians(30); wrh = lam + lam * math.cos(a30)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.04, width_ratios=[lam + 2.0, lam + 2.0, wrh + 2.0, lam + 2.0]))
# (a) A + C
ax = axs[0]; disks(ax, [P0, P1, Ta, Tc])
ax.add_patch(Polygon([P0, P1, Ta], closed=True, fc=COL["A"], alpha=0.75, ec="none", zorder=2))
ax.add_patch(Polygon([P0, Tc, P1], closed=True, fc=COL["C"], alpha=0.75, ec="none", zorder=2))
for a, b in ((P0, Ta), (Ta, P1), (P0, P1)): seg(ax, a, b, False)
for a, b in ((P0, Tc), (Tc, P1)): seg(ax, a, b, True)
ax.plot([Ta[0], Tc[0]], [Ta[1], Tc[1]], ":", c="0.35", lw=1.2, zorder=3)
ax.text(lam / 2 + 0.08, 0.62 * hA, r"$\lambda$", fontsize=10, zorder=6); ax.text(0.42, 0.06, r"$\lambda$", fontsize=10, zorder=6)
ax.set_title("(d)")
# (b) same particles as B + B
ax = axs[1]; disks(ax, [P0, P1, Ta, Tc])
ax.add_patch(Polygon([P0, Tc, Ta], closed=True, fc=COL["B"], alpha=0.75, ec="none", zorder=2))
ax.add_patch(Polygon([Tc, P1, Ta], closed=True, fc=COL["B"], alpha=0.55, ec="none", zorder=2))
for a, b in ((P0, Ta), (Ta, P1), (Ta, Tc)): seg(ax, a, b, False)
for a, b in ((P0, Tc), (Tc, P1)): seg(ax, a, b, True)
ax.plot([P0[0], P1[0]], [P0[1], P1[1]], ":", c="0.35", lw=1.2, zorder=3)
ax.text(lam / 2 + 0.08, 0.62 * hA, r"$\lambda$", fontsize=10, zorder=6); ax.text(0.42, 0.06, r"$\lambda$", fontsize=10, zorder=6)
ax.set_title("(e)")
# (c) the 30-degree rhombus of the tilings (B + B sharing the CORE edge)
ax = axs[2]
a = math.radians(30); Q0 = np.array([0.0, 0.0]); Q1 = np.array([lam, 0.0]); Q3 = lam * np.array([math.cos(a), math.sin(a)]); Q2 = Q1 + Q3
cshift = np.array([0.0, -0.55]); Q0, Q1, Q2, Q3 = (q + cshift for q in (Q0, Q1, Q2, Q3))
disks(ax, [Q0, Q1, Q2, Q3])
ax.add_patch(Polygon([Q0, Q1, Q3], closed=True, fc=COL["B"], alpha=0.75, ec="none", zorder=2))
ax.add_patch(Polygon([Q1, Q2, Q3], closed=True, fc=COL["B"], alpha=0.55, ec="none", zorder=2))
for p, q in ((Q0, Q1), (Q1, Q2), (Q2, Q3), (Q3, Q0)): seg(ax, p, q, False)
seg(ax, Q1, Q3, True)
ax.set_title("(f)")
for ax in axs[:2]:
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.0, lam + 1.0); ax.set_ylim(-1.3, hA + 1.0)
axs[2].set_aspect("equal"); axs[2].axis("off"); axs[2].set_xlim(-1.0, Q2[0] + 1.0); axs[2].set_ylim(-1.3, hA + 1.0)
# (d) square of side lambda = A + 2B + C (only at lambda*)
ax = axs[3]; o = np.array([0.0, -0.55])
S0, S1_, S2_, S3_ = o + np.array([0, 0]), o + np.array([lam, 0]), o + np.array([lam, lam]), o + np.array([0, lam])
Tq = o + np.array([lam / 2, math.sqrt(3) / 2 * lam])
disks(ax, [S0, S1_, S2_, S3_, Tq])
ax.add_patch(Polygon([S0, S1_, Tq], closed=True, fc=COL["A"], alpha=0.75, ec="none", zorder=2))
ax.add_patch(Polygon([S0, Tq, S3_], closed=True, fc=COL["B"], alpha=0.75, ec="none", zorder=2))
ax.add_patch(Polygon([S1_, S2_, Tq], closed=True, fc=COL["B"], alpha=0.55, ec="none", zorder=2))
ax.add_patch(Polygon([Tq, S2_, S3_], closed=True, fc=COL["C"], alpha=0.85, ec="none", zorder=2))
for p, q in ((S0, S1_), (S1_, S2_), (S2_, S3_), (S3_, S0), (S0, Tq), (S1_, Tq)): seg(ax, p, q, False)
for p, q in ((Tq, S2_), (Tq, S3_)): seg(ax, p, q, True)
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.0, lam + 1.0); ax.set_ylim(-1.3, hA + 1.0)
ax.set_title("(g)")
save(fig, "fig3b")
print("ok")
