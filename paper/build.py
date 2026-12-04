import math, subprocess, re
src = open('hcss_tiling_v2.src.tex').read()
sh = 0.0145
# (lam, P, T, DtB, eB2s, DtA, eA2s, source) -- values before the correction, errors 2 sigma
p7 = [(1.75,.951,.06,-.078,.037,.616,.031),(1.75,.986,.06,.164,.025,.280,.028),(1.75,1.021,.06,.404,.031,-.045,.033),
(1.78,.893,.06,-.241,.024,.466,.020),(1.78,.928,.06,.005,.032,.110,.034),(1.78,.963,.06,.259,.030,-.238,.033),(1.78,.916,.08,-.165,.030,-.071,.027),
(1.80,.858,.06,-.336,.028,.373,.027),(1.80,.893,.06,-.079,.032,.009,.029),(1.80,.928,.06,.166,.028,-.373,.028),
(1.85,.778,.06,-.531,.026,.207,.028),(1.85,.813,.06,-.255,.028,-.208,.025),(1.85,.848,.06,.004,.016,-.634,.017),
(1.90,.735,.06,-.426,.025,-.217,.030),(1.90,.735,.08,-.335,.030,-.357,.032),(1.91,.728,.06,-.372,.016,-.307,.024),
(1.92,.721,.06,-.322,.020,-.385,.020),(1.92,.721,.08,-.261,.034,-.478,.032),(1.92,.735,.06,-.215,.023,-.589,.023),
(1.93,.735,.06,-.105,.025,-.763,.027),(1.93,.735,.08,-.098,.029,-.761,.027)]
p4 = [(1.93,.660,.06,-.732,.021,.302,.022),(1.93,.700,.06,-.400,.022,-.263,.025),(1.93,.760,.06,.091,.029,-1.126,.024),
(1.93,.700,.08,-.323,.019,-.396,.018),(1.93,.770,.08,.121,.023,-1.142,.018),(1.94,.702,.06,-.267,.024,-.454,.010),
(1.96,.676,.06,-.247,.031,-.377,.013),(1.96,.735,.06,.278,.019,-1.258,.016)]
# predicted winners (results4, results7): disagreements listed explicitly
LS=2*math.cos(math.radians(15)); et=12/19
vA=lambda l: math.sqrt(3)/2*l*l; vB=lambda l: math.sqrt(l*l-0.25)
kap=lambda l: 1.66+(1.88-1.66)*(l-1.75)/(1.92-1.75)
vt=lambda l: max(l,LS)**2*(14*math.sqrt(3)+24)/76-kap(l)*max(0,LS-l)
sB, sA = 0.125, 0.768
def predict(l,P,T):
    dB=((et-1)+P*(vt(l)-vB(l)))/T-sB; dA=(et+P*(vt(l)-vA(l)))/T-sA
    v={'t':0.0,'B':-dB,'A':-dA}; return min(v,key=v.get), dB, dA
rows = []
def fmt(v, e): return "%+.3f(%d)" % (v, round(e*1000))
for (l,P,T,b,eb,a,ea) in sorted(p7+p4, key=lambda r:(r[2], r[0], r[1])):
    b -= sh; a -= sh; sb, sa = eb/2, ea/2
    if b < 0 and a < 0: w = 't'
    elif b > 0 and (b - a) > 0 and a < b: w = 'B' if a < 0 or b - 0 > 0 and (a - b) < 0 and a < 0 else None
    else: w = None
    # lowest of the three: g_t = 0, g_B = -b, g_A = -a (relative to tiling)
    vals = {'t': 0.0, 'B': -b, 'A': -a}; w = min(vals, key=vals.get)
    tie = ''
    second = sorted(vals.values())[1] - sorted(vals.values())[0]
    err2 = 2*(sb if (w == 'B' or (w == 't' and -b == sorted(vals.values())[1])) else sa)
    others = sorted(vals, key=vals.get)
    if second < err2 and 't' in others[:2]: tie = '$\\approx$' + (others[1] if others[0]==w else others[0])
    pred, pdB, pdA = predict(l,P,T)
    rows.append((l,P,T,fmt(b,sb),fmt(a,sa), {'t':'tiling','A':'A','B':'B'}[w] + (tie.replace('t','tiling') if tie else ''), {'t':'tiling','A':'A','B':'B'}[pred]))
n_agree = sum(1 for r in rows if r[5].split('$')[0] == r[6])
print('rows', len(rows), 'agree', n_agree)
for r in rows: print(r)
tab = ["\\begin{table*}[t]","\\caption{\\label{tab:points}Frenkel--Ladd free-energy differences per particle between the 3.12.12 tiling and the B and A crystals, $\\Delta_{\\rm tB}$ and $\\Delta_{\\rm tA}$ (in units of $\\kT$, one standard error in parentheses), the structure of lowest free energy, and the prediction of Eq.~(\\ref{eq:window}). A tie ($\\approx$) means that the two lowest structures differ by less than two standard errors. $N=931$ for the tiling.}",
"\\begin{ruledtabular}","\\begin{tabular}{cccddll}","$\\lambda$ & $P^*$ & $T^*$ & \\multicolumn{1}{c}{$\\Delta_{\\rm tB}$} & \\multicolumn{1}{c}{$\\Delta_{\\rm tA}$} & lowest & predicted\\\\","\\hline"]
for r in rows: tab.append("%.2f & %.3f & %.2f & %s & %s & %s & %s\\\\" % r)
tab += ["\\end{tabular}","\\end{ruledtabular}","\\end{table*}"]
src = src.replace('%%STATETABLE%%', "\n".join(tab))
for key in ('COEXCAPTION','DEFECTCAPTION','MELTTEXT','MELTMETHOD','TSCAN'):
    try: txt = open('parts/%s.tex' % key).read().strip()
    except FileNotFoundError: txt = ''
    src = src.replace('%%' + key + '%%', txt)
open('hcss_tiling_v2.tex','w').write(src)
