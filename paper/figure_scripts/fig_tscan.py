import os as _os; PAPER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + "/"; REPO = _os.path.dirname(PAPER[:-1]) + "/"
import sys, json, math, numpy as np
sys.path.insert(0, (PAPER + 'figure_scripts'))
from common import *
R = json.load(open((REPO + 'results11/fe_tscan/summary.json')))
l = 1.93; et = 12/19; vA = math.sqrt(3)/2*l*l; vB = math.sqrt(l*l-0.25)
vt = LS**2*(14*math.sqrt(3)+24)/76 - (1.66+(1.88-1.66)*(l-1.75)/(1.92-1.75))*(LS-l)
sB, sA = 0.125, 0.768
Ts = np.array([0.04, 0.06, 0.08, 0.10]); keys = ['0.04', '0.06', '0.08', '0.10']
Ps = np.array([0.64, 0.67, 0.70, 0.735, 0.77])
pmin = lambda T: (et - T*sA)/(vA - vt); pmax = lambda T: (1 - et + T*sB)/(vt - vB)
tt = np.linspace(0, 0.11, 50)
fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.9))
a = ax[0]
a.fill_between(tt, pmin(tt), pmax(tt), color="#F2C94C", alpha=0.35, lw=0)
a.plot(tt, pmin(tt), 'k-', lw=0.8); a.plot(tt, pmax(tt), 'k-', lw=0.8)
mA = [R[k]['PtA'] for k in keys]; mB = [R[k]['PtB'] for k in keys]
a.plot(Ts[:3], mA[:3], 'o', color=COL['A'], ms=5, label='tiling–A'); a.plot(Ts[:3], mB[:3], 's', color=COL['B'], ms=5, label='tiling–B')
a.plot(Ts[3:], mA[3:], 'o', mfc='none', color=COL['A'], ms=5); a.plot(Ts[3:], mB[3:], 's', mfc='none', color=COL['B'], ms=5)
a.text(0.075, 0.60, 'A', fontsize=10); a.text(0.075, 0.775, 'B', fontsize=10); a.text(0.082, 0.705, 'tiling', fontsize=9)
a.set_xlim(0, 0.11); a.set_ylim(0.58, 0.80); a.set_xlabel(r'$T^*$'); a.set_ylabel(r'$P^*$'); a.legend(frameon=False, loc='lower left')
a.set_title('(a)')
b = ax[1]
for k, T, mk in zip(keys, Ts, ['v', 'o', 's', 'D']):
    r = R[k]; fill = dict() if T < 0.09 else dict(mfc='none')
    b.errorbar(Ps, T*np.array(r['dB']), yerr=T*np.array(r['eB'])/2, fmt=mk, color=COL['B'], ms=4, lw=0.6, **fill)
    b.errorbar(Ps, T*np.array(r['dA']), yerr=T*np.array(r['eA'])/2, fmt=mk, color=COL['A'], ms=4, lw=0.6, label=r'$T^*=%s$' % k, **fill)
    pp = np.linspace(0.63, 0.78, 10)
    b.plot(pp, (et-1) + pp*(vt-vB) - T*sB, '-', color=COL['B'], lw=0.5); b.plot(pp, et + pp*(vt-vA) - T*sA, '-', color=COL['A'], lw=0.5)
b.axhline(0, color='k', lw=0.5, ls=':'); b.set_xlabel(r'$P^*$'); b.set_ylabel(r'$k_BT\,\Delta/\varepsilon$'); b.set_ylim(-0.175, 0.07); b.legend(frameon=False, loc='lower left', ncol=2, handletextpad=0.2, columnspacing=1.0)
b.text(0.645, 0.062, r'$\Delta_{\rm tA}$', color=COL['A']); b.text(0.745, 0.028, r'$\Delta_{\rm tB}$', color=COL['B'])
b.set_title('(b)')
fig.tight_layout(); save(fig, 'fig5T')
for k, T in zip(keys, Ts): print(k, 'meas', round(R[k]['PtA'], 4), round(R[k]['PtB'], 4), 'pred', round(pmin(T), 4), round(pmax(T), 4), 'slopes pred', (vt-vB)/T, (vt-vA)/T)
print('pred slopes dP/dT', -sA/(vA-vt), sB/(vt-vB), 'P0', et/(vA-vt), (1-et)/(vt-vB), 'vt', vt)
print('meas fit', np.polyfit(Ts[:3], mA[:3], 1), np.polyfit(Ts[:3], mB[:3], 1))
for k,T in zip(keys,Ts):
    r=R[k]; print(k,'max dev', max(abs(np.array(r['dB'])-((et-1)+Ps*(vt-vB))/T+sB)), max(abs(np.array(r['dA'])-(et+Ps*(vt-vA))/T+sA)))
