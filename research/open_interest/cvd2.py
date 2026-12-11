import os, numpy as np, pandas as pd
from scipy import stats
d = pd.read_csv('cache/cvd.csv', index_col=0, parse_dates=True).dropna()
d = d.iloc[:-1] if d.index[-1] >= pd.Timestamp.today().normalize() else d
c = d.spot_c
f30 = c.shift(-30) / c - 1
f90 = c.shift(-90) / c - 1
for w in (14, 30):
    perp = d.perp_net.rolling(w).sum() / d.perp_vol.rolling(w).sum() * 100
    spot = d.spot_net.rolling(w).sum() / d.spot_vol.rolling(w).sum() * 100
    pz = (perp - perp.rolling(365, min_periods=180).mean()) / perp.rolling(365, min_periods=180).std()
    print(f'\n== window {w}d: perp imbalance mean by year', perp.groupby(perp.index.year).mean().round(2).to_dict())
    for name, x in (('perp raw', perp), ('perp z365', pz), ('spot raw', spot)):
        me = pd.DataFrame({'x': x, 'f30': f30, 'p': c.pct_change(w)}).resample('ME').last().dropna()
        r, p = stats.spearmanr(me.x, me.f30)
        yr = me.groupby(me.index.year).apply(lambda g: stats.spearmanr(g.x, g.f30)[0]).round(2).to_dict()
        s24 = me[me.index >= '2024']; r24, p24 = stats.spearmanr(s24.x, s24.f30)
        print(f'  {name:9s} month-end vs next 30d: rho {r:+.2f} p {p:.3f} (n {len(me)}) | 2024+ {r24:+.2f} p {p24:.3f} | by yr {yr}')
    q = pz.rank(pct=True)
    for start in ('2021', '2024'):
        s = pz.index >= start
        for lab, m in (('perp z bottom 10%', (q < .1) & s), ('perp z top 10%', (q > .9) & s), ('all', pd.Series(s, index=pz.index))):
            print(f'   {start}+ {lab:18s} n {int(m.sum()):4d} med30 {f30[m].median()*100:+5.1f} up30 {(f30[m]>0).mean()*100:3.0f}%  med90 {f90[m].median()*100:+5.1f}')
    print('  latest perp', round(perp.iloc[-1], 2), 'z', round(pz.iloc[-1], 2), 'pct', round((pz.dropna() < pz.iloc[-1]).mean()*100))
