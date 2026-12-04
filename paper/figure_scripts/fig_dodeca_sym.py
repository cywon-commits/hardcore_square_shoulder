import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, math, pickle, numpy as np
sys.path.insert(0, (REPO + ""))
exec(open("/tmp/dsym.py").read())
from common import *
D = pickle.load(open("/tmp/dodeca_classes.pkl", "rb")); keys, raw, reps = D["keys"], D["raw"], D["reps"]
def tiles_of(k):
    P = np.vstack([B, np.array([to_xy(t) for t in k])]); n = len(P)
    d = np.linalg.norm(P[:, None] - P[None], axis=2)
    unit = np.abs(d - 1) < 1e-6; core = np.abs(d - 2 * math.sin(math.pi / 12)) < 1e-6
    rh = []; cov = []
    for i in range(n):
        for j in range(i + 1, n):
            if core[i, j]:
                cn = [m for m in range(n) if unit[i, m] and unit[j, m]]
                if len(cn) == 2:
                    quad = [P[i], P[cn[0]], P[j], P[cn[1]]]; rh.append(np.array(quad))
    def cr(u, v): return u[0] * v[1] - u[1] * v[0]
    def inside(poly, c):
        s = [cr(poly[(a + 1) % len(poly)] - poly[a], c - poly[a]) for a in range(len(poly))]
        return all(x > 1e-9 for x in s) or all(x < -1e-9 for x in s)
    bary = [(a, b, 1 - a - b) for a in np.linspace(0.05, 0.9, 7) for b in np.linspace(0.05, 0.9, 7) if a + b < 0.95]
    def inside_rh(c, tris=()):
        return any(inside(q, c) for q in rh) or any(inside(t, c) for t in tris)
    tri = []
    for i in range(n):
        for j in range(i + 1, n):
            if not unit[i, j]: continue
            for m in range(j + 1, n):
                if unit[i, m] and unit[j, m]:
                    T3 = np.array([P[i], P[j], P[m]])
                    pts = [a * T3[0] + b * T3[1] + g * T3[2] for a, b, g in bary]
                    if not any(inside_rh(c, tri) for c in pts) and not any(inside(T3, P[x]) for x in range(n)):
                        tri.append(T3)
    return rh, tri, P
order = [("(12, 12)", r"$D_{12}$", "1 filling"), ("(6, 0)", r"$C_6$", "4"), ("(4, 0)", r"$C_4$", "6"), ("(3, 0)", r"$C_3$", "8"),
         ("(2, 2)", r"$D_2$", "12 (2 orbits)"), ("(2, 0)", r"$C_2$", "48 (4)"), ("(1, 1)", r"$D_1$", "252 (21)"), ("(1, 0)", r"$C_1$", "5496 (229)")]
fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.1))
for ax, (key, name, txt) in zip(axs.ravel(), order):
    i = reps[key][0]; rh, tri, P = tiles_of(keys[i])
    for q in rh: ax.add_patch(Polygon(q, closed=True, fc=COL["B"], ec="k", lw=0.4, alpha=0.6))
    for t in tri: ax.add_patch(Polygon(t, closed=True, fc=COL["A"], ec="k", lw=0.4, alpha=0.6))
    nr, mir = raw[i]
    for m in mir:                                   # mirror axes: angle 15*m deg through the centre
        a = math.radians(15 * m); r = 2.05
        ax.plot([-r * math.cos(a), r * math.cos(a)], [-r * math.sin(a), r * math.sin(a)], "--", c="#A32D2D", lw=0.9)
    if nr > 1:
        ax.plot(0, 0, marker=(nr, 0, 0) if nr > 2 else "o", ms=7 if nr > 2 else 5, c="#185FA5", mec="k", mew=0.4)
    ax.set_xlim(-2.1, 2.1); ax.set_ylim(-2.1, 2.1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{name}: {txt}", fontsize=9)
    assert len(rh) == 12 and len(tri) == 12, (key, len(rh), len(tri))
fig.text(0.5, 0.005, "5827 fillings = 260 orbits under $D_{12}$; dashed: mirror axes, centre symbol: rotation axis", ha="center", fontsize=8.5)
save(fig, "fig_dodecagon_symmetry")
print("ok")
