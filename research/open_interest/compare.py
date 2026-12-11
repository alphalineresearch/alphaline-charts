"""Apples-to-apples: every signal vs BTC's next 30d and 90d. Month-end Spearman (non-overlapping for 30d),
event stats, full period (2020-10+) and 2024+."""
import os, sys, glob
sys.path.insert(0, os.path.abspath('.'))
import numpy as np, pandas as pd
from scipy import stats
import generate_btc_funding_rate as F, generate_btc_coinbase_premium as P
R = '../research'
cvd = pd.read_csv(f'{R}/open_interest/cache/cvd.csv', index_col=0, parse_dates=True).dropna().iloc[:-1]
c = cvd.spot_c
idx = c.index
sig = pd.DataFrame(index=idx)
pf = cvd.perp_net.rolling(14).sum() / cvd.perp_vol.rolling(14).sum()
p14 = c.pct_change(14)
sig['perp_flow'] = pf
rk = lambda s: s.rolling(365, min_periods=180).rank(pct=True)
sig['perp_div'] = rk(pf) - rk(p14)                     # flow stronger than price → +
f = F.build(); sig['funding_7d'] = f['avg'].reindex(idx)
p = P.build(); sig['cb_premium_z'] = p['daily']['z'].reindex(idx)
st = pd.read_csv(f'{R}/stablecoins/cache/daily.csv', index_col=0, parse_dates=True)
sig['stable_30d_growth'] = (st.total.diff(30) / st.total.shift(30)).reindex(idx)
sig['usdc_30d_mint'] = (st.usdc.diff(30) / st.total.shift(30)).reindex(idx)
oi = pd.read_csv(f'{R}/open_interest/cache/oi_daily.csv', index_col=0, parse_dates=True)
V = ['binance', 'bybit_linear', 'bybit_inverse']; x = oi[V].where(oi[V] > 0)
x = x.where((x / x.rolling(5, center=True, min_periods=3).median() - 1).abs() < .25).ffill(limit=3).sum(axis=1, min_count=3)
sig['oi_vs_90d'] = (x / x.rolling(90).mean() - 1).reindex(idx)
sig['price_mom_14d'] = p14
sig = sig[sig.index >= '2020-10-01']
f30, f90 = (c.shift(-h) / c - 1 for h in (30, 90))
rows = []
for k in sig.columns:
    for start in ('2020-10', '2024-01'):
        me = pd.DataFrame({'x': sig[k], 'f30': f30, 'f90': f90})
        me = me[me.index >= start].resample('ME').last().dropna(subset=['x', 'f30'])
        r30, p30 = stats.spearmanr(me.x, me.f30)
        q = me.dropna(subset=['f90']).iloc[::3]
        r90, p90 = stats.spearmanr(q.x, q.f90)
        yrs = me.groupby(me.index.year).apply(lambda g: stats.spearmanr(g.x, g.f30)[0] if len(g) > 3 else np.nan).dropna()
        rows.append([k, start[:4] + '+', len(me), round(r30, 2), round(p30, 3), round(r90, 2), round(p90, 3),
                     f'{(np.sign(yrs) == np.sign(r30)).sum()}/{len(yrs)}'])
t = pd.DataFrame(rows, columns=['signal', 'from', 'months', 'rho30', 'p30', 'rho90', 'p90', 'yrs_same_sign'])
print(t.to_string(index=False))
print('\nlatest:', sig.iloc[-1].round(3).to_dict())
# divergence events
d = pd.DataFrame({'div': sig.perp_div, 'p14': p14, 'f30': f30}).dropna()
for start in ('2020', '2024'):
    for lab, m in (('bull div (price down, flow strong)', (d.p14 < 0) & (d['div'] > .4)),
                   ('bear div (price up, flow weak)', (d.p14 > 0) & (d['div'] < -.4))):
        mm = m & (d.index >= start); ep = (mm & ~mm.shift(1, fill_value=False)).sum()
        print(f'{start}+ {lab:36s} days {mm.sum():4d} episodes {ep:3d} med30 {d.f30[mm].median()*100:+5.1f}% up {(d.f30[mm]>0).mean()*100:3.0f}%')
