import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, json, math, time, numpy as np
sys.path.insert(0, (PAPER + "mod"))
from common import *
import hcss_mc as mc, tiling_mc as TM
from tiling_mc import diagnostics
# ---- tiling MC with corrected flips (beta = 1e3: only dU = 0 flips accepted)
class Pre(TM.Tiling):
    def __init__(self, s, box, seed=0):
        self.s = s.copy(); self.box = box.copy(); self.img = np.zeros((len(s), 2), np.int64); self.lam = TM.LS
        self.n_pairs = mc.total_count(self.s, *self.box, self.lam); self.rng = np.random.default_rng(seed); self.find_all_dodecagons()
import os, pickle
res = pickle.load(open((PAPER + "figs/approx_res.pkl"), "rb")) if os.path.exists((PAPER + "figs/approx_res.pkl")) else {}
for name in [n for n in ("dodeca", "approx2") if n not in res]:
    if name == "dodeca":
        s, box = mc.lattice_state("dodeca", TM.LS, 931, scale=1 + 1e-7, seed=2)
    else:
        z = np.load((PAPER + "mod/approx2_sym.npz")); s, box = z["s"], z["box"]
    T = Pre(s, box, 3); n0 = T.n_pairs; t0 = time.time()
    for sw in range(300):
        T.flip_sweep(len(T.s))
    d, (K, S) = diagnostics(T.cart(), mc.box_matrix(T.box))
    res[name] = (d, K, S); print(name, "pairs conserved", n0 == T.n_pairs, d["ring_h6"], d["ring_h12"], round(time.time() - t0))
json.dump({k: v[0] for k, v in res.items()}, open((PAPER + "figs/approx_diag.json"), "w")); pickle.dump(res, open((PAPER + "figs/approx_res.pkl"), "wb"))
# ---- figure
SIG = 2 + math.sqrt(3)
big12 = [np.array(t) for t in json.load(open((PAPER + "mod/big_12-gon.json")))[0]]
bigtri = [np.array(t) for t in json.load(open((PAPER + "mod/big_triangle.json")))[0]]
def kind_of(t):
    P = np.array(t); L = np.linalg.norm(P - np.roll(P, -1, 0), axis=1)
    return "A" if len(P) == 3 else "B"
fig = plt.figure(figsize=(7.0, 4.5)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.22, wspace=0.42)
for j, (tiles, title) in enumerate(((bigtri, "(a) inflated triangle\n7 A + 6 rhombi (1 of 20)"), (big12, "(b) inflated 12-gon\n180 A + 156 rhombi"))):
    ax = fig.add_subplot(gs[0, j])
    for t in tiles:
        ax.add_patch(Polygon(t, closed=True, fc=COL[kind_of(t)], ec="k", lw=0.25, alpha=0.6))
    # straight-edged outline that the zigzag (inflated) edges replace
    nC = 3 if j == 0 else 12; step = 4 if j == 0 else 1
    c = [np.zeros(2)]
    for k in range(nC - 1): c.append(c[-1] + SIG * np.array([math.cos(math.radians(30 * step * k)), math.sin(math.radians(30 * step * k))]))
    c = np.array(c + [c[0]]); ax.plot(c[:, 0], c[:, 1], "k--", lw=0.8)
    ax.set_aspect("equal"); ax.axis("off"); ax.autoscale_view(); ax.set_title(title)
# (c) the inflated edge: palindromic zero-area polyline
ax = fig.add_subplot(gs[0, 2])
dirs = [0, 30, -90, 30, 0]; p = [np.zeros(2)]
for d in dirs: p.append(p[-1] + [math.cos(math.radians(d)), math.sin(math.radians(d))])
p = np.array(p)
ax.plot([0, SIG], [0, 0], c="0.6", ls="--", lw=1); ax.plot(p[:, 0], p[:, 1], "o-", c="#A32D2D", lw=2, ms=4)
ax.fill_between([1, 1.866, 1.866], [0, 0.5, 0], color="#EF9F27", alpha=0.4); ax.fill_between([1.866, 2.732], [0, 0], [-0.5, 0], color="#185FA5", alpha=0.3)
ax.text(SIG / 2, 0.75, r"$[0^\circ,30^\circ,-90^\circ,30^\circ,0^\circ]$", ha="center", fontsize=8.5)
ax.text(SIG / 2, -0.72, r"length $2+\sqrt{3}$, zero area," + "\npalindromic", ha="center", va="top", fontsize=8.5)
ax.set_xlim(-0.2, SIG + 0.2); ax.set_ylim(-1.75, 1.1); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(c) inflated edge")
for j, (name, title) in enumerate((("dodeca", "(d) 3.12.12, after flips\n" + r"$\varepsilon_1=(2-\sqrt{3})^2$"), ("approx2", "(e) 2nd-order approximant\n" + r"$\varepsilon_2=(2-\sqrt{3})^4$"))):
    d, K, S = res[name]; ax = fig.add_subplot(gs[1, j]); m = S > 0.5
    ax.scatter(K[~m, 0], K[~m, 1], s=0.15, c="0.88", lw=0, rasterized=True)
    ax.scatter(K[m, 0], K[m, 1], s=np.clip(S[m], 0, 120) * 0.18, c=np.log10(S[m]), cmap="viridis", lw=0, vmin=-0.3, vmax=2.2, rasterized=True)
    ax.set_aspect("equal"); ax.set_xlim(-6.3, 6.3); ax.set_ylim(-6.3, 6.3); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title + "\n" + r"$h_6=%.2f$" % d["ring_h6"])
ax = fig.add_subplot(gs[1, 2]); x = np.arange(6); w = 0.38
ax.bar(x - w / 2, res["dodeca"][0]["shoulder_classes"], w, color="#7F77DD", label="3.12.12")
ax.bar(x + w / 2, res["approx2"][0]["shoulder_classes"], w, color="#1D9E75", label="2nd order")
ax.axhline(1 / 6, c="k", ls="--", lw=0.7); ax.set_ylim(0.12, 0.2)
ax.set_xticks(x); ax.set_xticklabels([str(i) for i in range(6)])
ax.set_xlabel(r"direction class $k$ ($\times30^\circ$)"); ax.set_ylabel("fraction", labelpad=2); ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_title("(f) shoulder-bond directions")
save(fig, "figC1")
print("fig07 done")
