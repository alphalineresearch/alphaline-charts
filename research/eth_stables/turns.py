import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '../../scripts')
from generate_rsi_charts import compute_rsi
d = pd.read_csv('cache/daily.csv', index_col=0, parse_dates=True)
d = d[d.index >= '2019-01-01']
s = d.eth_chain
w = d.resample('W-SUN').last()
for a in ('btc', 'eth'):
    w[f'{a}_rsi14'] = compute_rsi(w[a], 14); w[f'{a}_rsi52'] = compute_rsi(w[a], 52)
    # expanding percentile (no lookahead)
    for k in ('rsi14', 'rsi52'):
        x = w[f'{a}_{k}']; w[f'{a}_{k}_pct'] = x.expanding(26).apply(lambda v: (v[:-1] < v[-1]).mean() * 100 if len(v) > 1 else np.nan, raw=True)
c30 = s.pct_change(30) * 100
dd = (s / s.rolling(365, min_periods=60).max() - 1) * 100
low = s.rolling(180, min_periods=30).min()
off_low = (s / low - 1) * 100
# turn: 30d change goes from <=0 to >0 after >=45 days negative, while supply >=5% below 1y high
neg_run = (c30 <= 0).astype(int).groupby((c30 > 0).cumsum()).cumsum()
turn = (c30 > 0) & (c30.shift(1) <= 0) & (neg_run.shift(1) >= 45) & (dd <= -5)
ev = turn[turn].index
def f(series, t, n):
    i = series.index.searchsorted(t); j = i + n
    return (series.iloc[j] / series.iloc[i] - 1) * 100 if j < len(series) else np.nan
rows = []
for t in ev:
    wk = w.loc[:t].iloc[-1]
    b = d.btc
    cyc_low = b.loc[t - pd.Timedelta(days=365):t + pd.Timedelta(days=365)]
    rows.append(dict(date=t.date(), supply=round(s[t], 1), dd_1y=round(dd[t], 1), neg_days=int(neg_run.shift(1)[t]),
                     btc=round(b[t]), btc_fwd90=round(f(b, t, 90), 1), btc_fwd180=round(f(b, t, 180), 1), btc_fwd365=round(f(b, t, 365), 1),
                     eth_fwd180=round(f(d.eth, t, 180), 1),
                     btc_low_date=cyc_low.idxmin().date(), days_vs_low=(t - cyc_low.idxmin()).days,
                     rsi14=round(wk.btc_rsi14, 1), rsi14_pct=round(wk.btc_rsi14_pct), rsi52=round(wk.btc_rsi52, 1), rsi52_pct=round(wk.btc_rsi52_pct)))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))
print('\ncurrent: supply %.1f, dd_1y %.1f, 30d %.2f%%, 7d %.2f%%, off 180d low %.2f%%, low date %s' % (
    s.iloc[-1], dd.iloc[-1], c30.iloc[-1], s.pct_change(7).iloc[-1]*100, off_low.iloc[-1], s.loc[s.index[-180]:].idxmin().date()))
print('neg run now', int(neg_run.iloc[-1]))
print(w[['btc', 'btc_rsi14', 'btc_rsi14_pct', 'btc_rsi52', 'btc_rsi52_pct', 'eth_rsi14', 'eth_rsi52']].tail(3).round(1).to_string())
print(s.loc['2026-10-01':].iloc[::5].round(2).to_string())
w.to_csv('cache/weekly.csv')
