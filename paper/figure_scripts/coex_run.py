import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, math, time, numpy as np
sys.path.insert(0, (REPO + ""))
import hcss_mc as mc
lam, T, P = 1.93, 0.06, 0.735; beta = 1 / T
s, box, lab = mc.slab_state("A", "hexlat", lam, 10, 10, 6, 1.035, seed=1)
img = np.zeros((len(s), 2), np.int64); n = mc.total_count(s, *box, lam); N = len(s)
rs = np.random.default_rng(1); dmax, dbox = 0.03, 0.001; tl, tu, tp, tang = 0.08, 0.20, 0.30, math.radians(15)
np.savez("coex/snap_%06d.npz" % 0, pos=mc.cart(s, box), box=mc.box_matrix(box), labels0=lab)
t0 = time.time()
for sw in range(1, 20001):
    n, ap, ab = mc.sweep_img(s, img, box, lam, beta, P, dmax, dbox, 0.0, n, int(rs.integers(1, 2**31 - 1)))
    n, _, _, _ = mc.flip_moves(s, img, box, lam, beta, N // 2, n, int(rs.integers(1, 2**31 - 1)), tl, tu, tp, tang)
    if sw % 250 == 0:
        np.savez("coex/snap_%06d.npz" % sw, pos=mc.cart(s, box), box=mc.box_matrix(box), labels0=lab, e=n / N)
        print(sw, round(time.time() - t0), n / N, flush=True)
