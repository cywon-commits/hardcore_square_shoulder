import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys; sys.path.insert(0, (PAPER + "mod"))
from common import *
import hcss_mc as mc
from scipy.spatial import Delaunay
vA = lambda l: math.sqrt(3)/2*l*l; vB = lambda l: math.sqrt(l*l - 0.25); vC = lambda l: l*math.sqrt(1 - l*l/4)
# ================= Figure 3: T=0 phase diagram near lambda* + the two entropy-bound constructions
def patch(kind, lam, N, seed, R):
    s, box = mc.lattice_state(kind, lam, N, scale=1.0, seed=seed)
    P = mc.cart(s, box); M = mc.box_matrix(box)
    imgs = np.vstack([P + i*M[:, 0] + j*M[:, 1] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    c = P.mean(0); imgs = imgs[np.linalg.norm(imgs - c, axis=1) < R + 3] - c
    tri = Delaunay(imgs); out = []
    for t in tri.simplices:
        pts = imgs[t]; L = np.linalg.norm(pts - np.roll(pts, -1, 0), axis=1)
        if L.max() > max(lam, LS) * 1.02 or np.linalg.norm(pts.mean(0)) > R: continue
        out.append((kind_by_sides(pts, lam), pts))
    return out
fig = plt.figure(figsize=(7.0, 3.1)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.08)
ax = fig.add_subplot(gs[0])
ls = np.linspace(1.86, 1.98, 300)
PAB = [1/(vA(l) - vB(l)) for l in ls]
PBAC = [0.5/(vB(l) - (vA(l) + 3*vC(l))/4) if l <= LS else np.nan for l in ls]
ax.plot(ls, PAB, c="#185FA5", lw=1.6, label=r"A $\leftrightarrow$ B")
ax.plot(ls, PBAC, c="#993C1D", lw=1.6, label=r"B $\leftrightarrow$ A+C")
ax.plot(LS, math.sqrt(3) - 1, "ko", ms=5); ax.annotate(r"$\lambda^*$, $P_{\rm t}=(\sqrt{3}-1)\varepsilon/\sigma^2$", (LS, math.sqrt(3) - 1), (1.864, 0.628), fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.text(1.966, 0.655, "A", fontsize=10, weight="bold"); ax.text(1.95, 0.80, "B", fontsize=10, weight="bold")
# left of lambda*: A below the blue line, B in the wedge, A+C above the brown line (labels at computed region centres)
_l = 1.882; ax.text(_l, 0.5 * (PAB[0] if False else 1 / (vA(_l) - vB(_l)) + 0.5 / (vB(_l) - (vA(_l) + 3 * vC(_l)) / 4)), "B", fontsize=10, weight="bold", ha="center", va="center")
ax.text(1.875, 0.735, "A", fontsize=10, weight="bold", ha="center")
ax.text(1.872, 0.95, "A+C", fontsize=10, weight="bold", ha="center")
ax.text(1.957, 0.845, r"no A+C for $\lambda>\lambda^*$" + "\n(A–C contact\nforbidden)", fontsize=7.5, ha="center", color="0.35")
ax.set_xlim(1.86, 1.98); ax.set_ylim(0.6, 0.99); ax.set_xlabel(r"$\lambda/\sigma$"); ax.set_ylabel(r"$P\sigma^2/\varepsilon$  ($T=0$)")
ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.47, 1.0), handlelength=1.5); ax.set_title("(a) triple point", fontsize=8.5)
for k, (kind, title) in enumerate((("hexlat", "(b) hexlat (cells outlined)\n" + r"$s_{\rm conf}\geq\ln 2/3=0.231$"), ("dodeca", "(c) 3.12.12 (12-gons outlined)\n" + r"$s_{\rm conf}\geq\ln5827/19=0.456$"))):
    RW = 6.8 if kind == "hexlat" else 11.0
    ax = fig.add_subplot(gs[k + 1])
    if kind == "hexlat": draw_tiles(ax, patch(kind, LS, 600, 3, RW), lw=0.25, alpha=0.35, core=None)
    else: draw_tiles(ax, patch(kind, LS, 600, 3, RW), lw=0.25, alpha=0.35, core=None)
    ax.set_xlim(-RW, RW); ax.set_ylim(-RW, RW); ax.set_title(title, fontsize=8.5)
    if kind == "hexlat":
        # outline the 30-degree hexagonal cells (same construction as hcss_mc.lattice_state("hexlat"))
        s0, box0 = mc.lattice_state("hexlat", LS, 600, scale=1.0, seed=3)
        P0 = mc.cart(s0, box0); c0 = P0.mean(0)
        Lh = LS; dg = math.radians
        uu = Lh * np.array([1.0, 0.0]); vv = Lh * np.array([math.cos(dg(30)), math.sin(dg(30))]); ww = Lh * np.array([math.cos(dg(60)), math.sin(dg(60))])
        T1h, T2h = uu + vv, vv + ww
        th = math.atan2(T1h[1], T1h[0]); Rm = np.array([[math.cos(-th), -math.sin(-th)], [math.sin(-th), math.cos(-th)]])
        Hx = np.array([np.zeros(2), uu, uu + vv, uu + vv + ww, vv + ww, ww, np.zeros(2)])
        # cell origins of the infinite periodic lattice, shifted into patch coordinates
        Mb0 = mc.box_matrix(box0); inv0 = np.linalg.inv(Mb0)
        for i in range(-12, 13):
            for j in range(-12, 13):
                V = (Hx + i * T1h + j * T2h) @ Rm.T
                cen = V[:6].mean(0)
                # wrap the cell centre to the image closest to the patch centre c0
                f = (cen - c0) @ inv0.T; f -= np.round(f); shift = f @ Mb0.T - (cen - c0)
                V = V + shift - c0
                if np.linalg.norm(V[:6].mean(0)) < RW + 3:
                    ax.plot(V[:, 0], V[:, 1], c="#0C447C", lw=2.0, solid_joinstyle="round", zorder=5)
        from matplotlib.patches import Circle as _C
        clip = _C((0, 0), RW - 0.3, transform=ax.transData)
        for ln in ax.lines: ln.set_clip_path(clip)
        ax.set_xlim(-RW, RW); ax.set_ylim(-RW, RW)
    if kind == "dodeca":
        # outline the 3.12.12 superstructure: dodecagons (dark) and the connecting triangles (orange)
        s0, box0 = mc.lattice_state("dodeca", LS, 600, scale=1.0, seed=3)
        P0 = mc.cart(s0, box0); M0 = mc.box_matrix(box0); c0 = P0.mean(0)
        import tiling_mc as TM
        T0 = TM.Tiling("dodeca", 600, seed=3)
        cen = np.array([v[0] for v in T0.dod.values()]) / (1 + 1e-7)
        cen = np.vstack([cen + i * M0[:, 0] + j * M0[:, 1] for i in (-1, 0, 1) for j in (-1, 0, 1)]) - c0
        cen = np.unique(np.round(cen, 4), axis=0)
        _D = LS / math.tan(math.radians(15)); _dm = np.linalg.norm(cen[:, None] - cen[None], axis=2)
        cen = cen[(np.abs(_dm - _D) < 1e-3).sum(1) >= 6]   # 3.12.12 skeleton only (random fillings can contain further regular 12-gons)
        cen = cen[np.linalg.norm(cen, axis=1) < RW + 6]
        Rd = LS / (2 * math.sin(math.radians(15)))
        ang = np.radians(15 + 30 * np.arange(13))
        for cc in cen:
            V = cc + Rd * np.stack([np.cos(ang), np.sin(ang)], 1)
            ax.plot(V[:, 0], V[:, 1], c="#0C447C", lw=2.0, solid_joinstyle="round", zorder=5)
        Dd = LS / math.tan(math.radians(15))
        for a in range(len(cen)):
            for b in range(a + 1, len(cen)):
                if abs(np.linalg.norm(cen[a] - cen[b]) - Dd) > 1e-3: continue
                for c3 in range(b + 1, len(cen)):
                    if abs(np.linalg.norm(cen[a] - cen[c3]) - Dd) > 1e-3 or abs(np.linalg.norm(cen[b] - cen[c3]) - Dd) > 1e-3: continue
                    g = (cen[a] + cen[b] + cen[c3]) / 3
                    cand = np.vstack([cc + Rd * np.stack([np.cos(ang[:12]), np.sin(ang[:12])], 1) for cc in (cen[a], cen[b], cen[c3])])
                    cand = cand[np.linalg.norm(cand - g, axis=1) < LS / math.sqrt(3) + 1e-3]
                    tv = []
                    for p_ in cand:
                        if all(np.linalg.norm(p_ - q_) > 1e-3 for q_ in tv): tv.append(p_)
                    tv = np.array(tv)
                    if len(tv) != 3: continue
                    o = np.argsort(np.arctan2(tv[:, 1] - g[1], tv[:, 0] - g[0])); tv = tv[o]
                    if np.linalg.norm(tv.mean(0)) < RW - 0.8:
                        ax.add_patch(Polygon(tv, closed=True, fc="#EF9F27", ec="#BA7517", lw=1.0, alpha=0.85, zorder=6))
        ax.set_xlim(-RW, RW); ax.set_ylim(-RW, RW)
        # clip outlines to the drawn disc of tiles
        from matplotlib.patches import Circle as _C
        clip = _C((0, 0), RW - 0.3, transform=ax.transData)
        for ln in ax.lines: ln.set_clip_path(clip)
save(fig, "fig3a")

# ================= Figure 4: hard-contact checks
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(wspace=0.38))
pts = [("A", 0.1088, 0.105, "^", COL["A"]), ("B", 0.1088, 0.095, "s", COL["B"]), ("tiling", 0.1088, 0.108, "o", COL["C"]),
       (None, 0.3265, 0.3077, "^", COL["A"]), (None, 0.3265, 0.3255, "s", COL["B"]), (None, 0.3265, 0.312, "o", COL["C"]),
       (r"jammed, $\lambda$=1.90", 0.1633, 0.151, "D", "k"), (r"jammed, $\lambda$=1.85", 0.1467, 0.132, "D", "0.4"), (r"jammed, $\lambda$=1.80", 0.1341, 0.124, "D", "0.7")]
for lab, x, y, m, c in pts: ax[0].plot(x, y, m, color=c, mec="k", mew=0.4, ms=6, label=lab)
xx = np.linspace(0, 0.36, 10); ax[0].plot(xx, xx, "k--", lw=0.8)
ax[0].set_xlabel(r"$2k_BT/P$"); ax[0].set_ylabel(r"$v - v_0$  (or $v - v_{\rm jam}$)"); ax[0].set_xlim(0, 0.36); ax[0].set_ylim(0, 0.36)
ax[0].legend(fontsize=8, frameon=False, loc="upper left", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2)
ax[0].text(0.03, 0.118, r"$T^*=0.04$", fontsize=8); ax[0].text(0.20, 0.327, r"$T^*=0.12$", fontsize=8); ax[0].set_title(r"(a) $v=v_0+2k_BT/P$", fontsize=8.5)
labels = [r"$\Delta h_0/k_BT$", "$-\\Delta c$\n(vibration)", "$-\\Delta s_{\\rm conf}$\n(tiling)", "$\\Delta$\n(total)"]
hexv = [0.005, 0.305, -0.231, 0.078]; dod = [0.006, 0.327, -0.456, -0.123]
x = np.arange(4); wdt = 0.36
ax[1].tick_params(axis="x", labelsize=8.5)
ax[1].bar(x - wdt/2, hexv, wdt, color=COL["B"], ec="k", lw=0.4, label="hexlat")
ax[1].bar(x + wdt/2, dod, wdt, color=COL["A"], ec="k", lw=0.4, label="3.12.12")
ax[1].errorbar([3 - wdt/2, 3 + wdt/2], [hexv[3], dod[3]], yerr=[0.012, 0.008], fmt="none", ecolor="k", capsize=2, lw=0.8); ax[1].axhline(0, c="k", lw=0.6); ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=8.5)
ax[1].set_ylabel(r"tiling $-$ B  ($k_B$ or $k_BT$ per particle)"); ax[1].legend(fontsize=8.5, frameon=False)
ax[1].set_title(r"(b) $\lambda=1.93$, $P=0.735$, $T^*=0.06$", fontsize=8.5)
save(fig, "fig4")

# ================= Figure 5: stability window theory + Frenkel-Ladd winners
def kap_fit(l):          # linear fit of the measured kappa_eff(lambda) (Fig. 6c, T* = 0.06)
    return 1.66 + (1.88 - 1.66) * (l - 1.75) / (1.92 - 1.75)
def vt(l, kap=None):
    L = max(l, LS); k = kap_fit(l) if kap is None else kap
    return L*L*(14*math.sqrt(3) + 24)/76 - k*max(0, LS - l)
et = 12/19; T0, P0, l0 = 0.06, 0.735, 1.93
DtB, DtA = -0.105 - 0.0145, -0.763 - 0.0145   # pilot 7 reference point (3.12.12, N = 931), corrected for the complete list of 5827 fillings
bh = lambda v, e: (e + P0*v)/T0
sB = -(DtB - (bh(vt(l0), et) - bh(vB(l0), 1.0)))
AB = DtB - DtA; cA = -(AB - (bh(vA(l0), 0) - bh(vB(l0), 1.0))); sA = sB - cA
data = {0.06: [(1.93, .66, "A"), (1.93, .70, "t"), (1.93, .735, "t"), (1.93, .76, "B"), (1.94, .702, "t"), (1.96, .676, "t"), (1.96, .735, "B"),
               (1.75, .951, "A"), (1.75, .986, "A"), (1.75, 1.021, "B"), (1.78, .893, "A"), (1.78, .928, "A"), (1.78, .963, "B"),
               (1.80, .858, "A"), (1.80, .893, "A="), (1.80, .928, "B"), (1.85, .778, "A"), (1.85, .813, "t"), (1.85, .848, "B="),
               (1.90, .735, "t"), (1.91, .728, "t"), (1.92, .721, "t"), (1.92, .735, "t")],
        0.08: [(1.93, .70, "t"), (1.93, .77, "B"), (1.93, .735, "t"), (1.90, .735, "t"), (1.92, .721, "t"), (1.78, .916, "t")]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True, gridspec_kw=dict(wspace=0.06))
ll = np.linspace(1.73, 1.98, 400)
for ax, T in zip(axs, (0.06, 0.08)):
    lo = np.array([(et - T*sA)/(vA(l) - vt(l)) for l in ll]); hi = np.array([(1 - et + T*sB)/(vt(l) - vB(l)) for l in ll])
    m = hi > lo
    ax.fill_between(ll[m], lo[m], hi[m], color="#EF9F27", alpha=0.45, lw=0, label=r"tiling (theory, $\kappa_{\rm eff}(\lambda)$)")
    ax.plot(ll, lo, c="0.3", lw=0.6, ls="--"); ax.plot(ll, hi, c="0.3", lw=0.6)
    ax.axvline(LS, c="0.6", ls=":", lw=0.8)
    for (l, P, wnr) in data[T]:
        st = {"t": dict(marker="o", mfc="#1D9E75"), "A": dict(marker="^", mfc="0.85"), "B": dict(marker="s", mfc="0.55"), "A=": dict(marker="^", mfc="#9FE1CB"), "B=": dict(marker="s", mfc="#9FE1CB")}[wnr]
        ax.plot(l, P, ls="none", mec="k", mew=0.5, ms=6, **st)
    ax.set_xlim(1.73, 1.98); ax.set_ylim(0.62, 1.04); ax.set_xlabel(r"$\lambda/\sigma$"); ax.set_title("(a)" if T == 0.06 else "(b)"); ax.text(0.97, 0.95, fr"$T^*={T}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
axs[0].set_ylabel(r"$P\sigma^2/\varepsilon$")
h = [plt.Line2D([], [], ls="none", marker="o", mfc="#1D9E75", mec="k", ms=6), plt.Line2D([], [], ls="none", marker="^", mfc="0.85", mec="k", ms=6),
     plt.Line2D([], [], ls="none", marker="s", mfc="0.55", mec="k", ms=6), plt.Line2D([], [], ls="none", marker="^", mfc="#9FE1CB", mec="k", ms=6), plt.Line2D([], [], ls="none", marker="s", mfc="#9FE1CB", mec="k", ms=6)]
axs[1].legend(h, ["tiling lowest", "A lowest", "B lowest", "tiling = A (tie)", "tiling = B (tie)"], fontsize=8.5, frameon=False, loc="lower left")
save(fig, "fig5")

# ================= Figure 6: constraint counting, jammed volume, kappa_eff
import jam_volume as JV
lams = [1.70, 1.72, 1.75, 1.78, 1.80, 1.85, 1.90, 1.92, LS]; vj = []
rng = np.random.default_rng(0); fills = rng.integers(5827, size=4)
for l in lams:
    vals = []
    for f in fills:
        r = JV.jam([int(f)], l)
        if r["success"] and np.isfinite(r["v"]) and r["v"] > 0 and r["newS"] == 0: vals.append(r["v"])
    vj.append(np.mean(vals))
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.5))
lc = [1.75, 1.80, 1.85, 1.90, 1.92]
ax[0].plot(lc, [39]*len(lc), "o", c="#185FA5", ms=5); ax[0].plot([LS], [66], "o", c="#A32D2D", ms=6); ax[0].plot([1.94, 1.96, 1.98], [60]*3, "o", c="#EF9F27", ms=5)
ax[0].axhline(39, c="k", ls="--", lw=0.7); ax[0].text(1.745, 33, "degrees of freedom = 39", fontsize=8)
ax[0].set_xlabel(r"$\lambda/\sigma$"); ax[0].set_ylabel("active contacts per 12-gon"); ax[0].set_ylim(30, 72); ax[0].set_title("(a) isostatic / overconstrained", fontsize=8.5)
ax[0].text(LS + 0.003, 66, r" $\lambda^*$", fontsize=8.5)
lg = np.linspace(1.70, 1.98, 100)
ax[1].plot(lg, [vt(l, 0) if l >= LS else vt(LS, 0) for l in lg], c="0.4", ls="--", lw=0.9, label="ideal (stretched)")
ax[1].plot(lams, vj, "o-", c="#185FA5", ms=4, lw=1, label=r"jammed $v_{\rm jam}$")
ax[1].plot(lg[lg >= LS], [vt(l, 0) for l in lg[lg >= LS]], c="#EF9F27", lw=1.2)
ax[1].set_xlabel(r"$\lambda/\sigma$"); ax[1].set_ylabel(r"$v_0$ of the tiling"); ax[1].legend(fontsize=7.5, frameon=False, loc="lower right"); ax[1].set_title(r"(b) slope $\kappa_{\rm jam}=1.48$", fontsize=8.5)
kl = [1.75, 1.78, 1.80, 1.85, 1.90, 1.91, 1.92]; kv = [1.66, 1.69, 1.71, 1.78, 1.90, 1.88, 1.87]; ke = [0.01, 0.01, 0.01, 0.02, 0.06, 0.06, 0.15]
ax[2].errorbar(kl, kv, yerr=ke, fmt="o", c="#1D9E75", ms=4, capsize=2, lw=0.8, label=r"$T^*=0.06$")
ax[2].errorbar([1.78, 1.90, 1.92], [1.73, 1.85, 1.76], yerr=[0.02, 0.10, 0.32], fmt="s", c="#7F77DD", ms=4, capsize=2, lw=0.8, label=r"$T^*=0.08$")
ax[2].axhline(1.48, c="#185FA5", ls="--", lw=0.8); ax[2].text(1.745, 1.50, r"$\kappa_{\rm jam}$", fontsize=8.5, color="#185FA5")
ax[2].set_xlabel(r"$\lambda/\sigma$"); ax[2].set_ylabel(r"$\kappa_{\rm eff}$"); ax[2].set_ylim(1.4, 2.15); ax[2].legend(fontsize=8.5, frameon=False, loc="upper left")
ax[2].set_title("(c) effective volume slope", fontsize=8.5)
save(fig, "fig6")
print("sB sA", round(sB,3), round(sA,3)); print("vjam", [round(x, 4) for x in vj])

