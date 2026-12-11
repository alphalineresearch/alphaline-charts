import pandas as pd, numpy as np
from scipy import stats
d = pd.read_csv('cache/cvd.csv', index_col=0, parse_dates=True).dropna().iloc[:-1]
c = d.spot_c
pf = (d.perp_net.rolling(14).sum() / d.perp_vol.rolling(14).sum())
p14 = c.pct_change(14); f30 = c.shift(-30) / c - 1; past30 = c.pct_change(30)
print('corr perp flow vs past 14d return:', round(stats.spearmanr(pf, p14, nan_policy='omit')[0], 2))
print('corr perp flow vs past 30d return:', round(stats.spearmanr(pf, past30, nan_policy='omit')[0], 2))
me = pd.DataFrame({'pf': pf, 'p14': p14, 'p30': past30, 'f30': f30}).resample('ME').last().dropna()
for start in ('2020', '2024'):
    s = me[me.index >= start]
    r = lambda a: stats.spearmanr(s[a], s.f30)
    rk = s.rank()
    res = rk.pf - np.polyval(np.polyfit(rk.p14, rk.pf, 1), rk.p14)
    print(f'{start}+ n={len(s)}: perp flow {r("pf")[0]:+.2f} (p {r("pf")[1]:.3f}) | price mom 14d {r("p14")[0]:+.2f} (p {r("p14")[1]:.3f}) '
          f'| 30d {r("p30")[0]:+.2f} | flow after removing price {stats.spearmanr(res, s.f30)[0]:+.2f} (p {stats.spearmanr(res, s.f30)[1]:.3f})')
# disagreement cases: price up but perps selling, price down but perps buying
dd = pd.DataFrame({'pf': pf, 'p14': p14, 'f30': f30}).dropna()
q = dd.pf.rank(pct=True)
for lab, m in (('price up 14d, perps buying (top 30%)', (dd.p14 > 0) & (q > .7)),
               ('price up 14d, perps selling (bottom 30%)', (dd.p14 > 0) & (q < .3)),
               ('price down 14d, perps buying (top 30%)', (dd.p14 < 0) & (q > .7)),
               ('price down 14d, perps selling (bottom 30%)', (dd.p14 < 0) & (q < .3))):
    for start in ('2020', '2024'):
        mm = m & (dd.index >= start)
        print(f'{lab:45s} {start}+ n {mm.sum():4d} med30 {dd.f30[mm].median()*100:+5.1f}% up {(dd.f30[mm]>0).mean()*100:3.0f}%')
