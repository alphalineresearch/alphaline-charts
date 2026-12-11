"""Does open interest tell you anything about BTC's next move?
Tests: OI flushes (sharp drops), OI build-ups (esp. with flat price), and whether OI predicts
direction or only volatility. OI in BTC terms (Binance USDT-M + Bybit linear + inverse)."""
import os
import glob

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
df = pd.read_csv(os.path.join(HERE, 'cache', 'oi_daily.csv'), index_col=0, parse_dates=True)
df = df[df.index >= '2020-10-01']
V = ['binance', 'bybit_linear', 'bybit_inverse']
x = df[V].where(df[V] > 0)
med = x.rolling(5, center=True, min_periods=3).median()
x = x.where((x / med - 1).abs() < 0.25)          # drop one-day spikes / zero prints
df[V] = x.ffill(limit=3)
df = df.dropna(subset=['binance', 'bybit_linear', 'bybit_inverse', 'close'])
oi = df[['binance', 'bybit_linear', 'bybit_inverse']].sum(axis=1)
c = df['close']

# glitch check
j = oi.pct_change()
print('largest 1d OI moves:\n', j.abs().nlargest(8).round(3))

# funding (equal-weight aggregate from the chart cache)
fund = []
for f in glob.glob(os.path.join(ROOT, 'data', 'funding', 'btc_*.csv')):
    x = pd.read_csv(f)
    x['time'] = pd.to_datetime(x['time']); x['rate'] = x['rate'].astype(float)
    hrs = x['time'].diff().dt.total_seconds().div(3600).median()
    s = x.set_index('time')['rate'].div(hrs).resample('D').mean() * 8760 * 100
    fund.append(s.rename(os.path.basename(f)))
fund = pd.concat(fund, axis=1).mean(axis=1).reindex(df.index)
f7 = fund.rolling(7).mean()

H = (7, 30, 90)
fwd = {h: c.shift(-h) / c - 1 for h in H}
fabs = {h: (np.log(c.shift(-h) / c)).abs() for h in H}
# forward realised vol next 30d
rv_next = np.log(c).diff().shift(-30).rolling(30).std().shift(-29) * np.sqrt(365)
rv_next = np.log(c).diff()[::-1].rolling(30).std()[::-1].shift(-1) * np.sqrt(365)
# max drawdown over next 30d
lowfwd = c[::-1].rolling(30, min_periods=1).min()[::-1].shift(-1)
dd_next = lowfwd / c - 1

feat = pd.DataFrame({
    'oi7': oi.pct_change(7) * 100, 'oi30': oi.pct_change(30) * 100,
    'p7': c.pct_change(7) * 100, 'p30': c.pct_change(30) * 100,
    'oi_vs90': (oi / oi.rolling(90).mean() - 1) * 100,
    'f7': f7,
})


def ev(mask, label, base_mask=None):
    m = mask.fillna(False)
    # episodes: separate by >=14 day gaps
    idx = m[m].index
    ep = (pd.Series(idx).diff().dt.days.fillna(99) >= 14).sum() if len(idx) else 0
    row = [label, int(m.sum()), int(ep)]
    for h in H:
        r = fwd[h][m].dropna()
        row += [r.median() * 100 if len(r) else np.nan, (r > 0).mean() * 100 if len(r) else np.nan]
    row += [rv_next[m].median() * 100, dd_next[m].median() * 100]
    return row


def table(rows):
    cols = ['cond', 'days', 'eps'] + sum([[f'med{h}', f'up{h}'] for h in H], []) + ['rv30next', 'dd30next']
    t = pd.DataFrame(rows, columns=cols).set_index('cond')
    print(t.round(1).to_string())


print('\n=== base and OI 7d change buckets ===')
rows = [ev(pd.Series(True, index=c.index), 'all days')]
for lo, hi in ((-100, -15), (-15, -10), (-10, -5), (-5, 0), (0, 5), (5, 10), (10, 15), (15, 100)):
    rows.append(ev((feat.oi7 > lo) & (feat.oi7 <= hi), f'OI 7d {lo}..{hi}%'))
table(rows)

print('\n=== flush = OI 7d drop AND price 7d drop ===')
rows = []
for oth in (-8, -10, -15):
    for pth in (-5, -10):
        rows.append(ev((feat.oi7 <= oth) & (feat.p7 <= pth), f'OI7<={oth}% & P7<={pth}%'))
    rows.append(ev((feat.oi7 <= oth) & (feat.p7 <= -5) & (feat.f7 < 0), f'OI7<={oth}% & P7<=-5% & f7<0'))
table(rows)

print('\n=== build-up: OI rising with flat price ===')
rows = []
for oth in (5, 10, 15):
    rows.append(ev((feat.oi7 >= oth) & (feat.p7.abs() <= 3), f'OI7>={oth}% & |P7|<=3%'))
    rows.append(ev((feat.oi30 >= 2 * oth) & (feat.p30.abs() <= 5), f'OI30>={2*oth}% & |P30|<=5%'))
rows.append(ev(feat.oi_vs90 >= 15, 'OI >=15% above 90d avg'))
rows.append(ev(feat.oi_vs90 <= -15, 'OI >=15% below 90d avg'))
table(rows)

print('\n=== Spearman correlations (full / 2024+) ===')
for start in ('2020', '2024'):
    sub = feat[feat.index >= start]
    tgt = pd.DataFrame({'fwd30': fwd[30], 'fwd90': fwd[90], 'abs30': fabs[30], 'rv30next': rv_next,
                        'dd30next': dd_next}).reindex(sub.index)
    print(f'-- from {start}')
    print(pd.concat([sub, tgt], axis=1).corr('spearman').loc[feat.columns, tgt.columns].round(2).to_string())

print('\n=== flush events since 2024 (OI7<=-10% & P7<=-5%), first day of each episode ===')
m = ((feat.oi7 <= -10) & (feat.p7 <= -5)).fillna(False)
d = m[m].index
starts = [x for i, x in enumerate(d) if i == 0 or (x - d[i - 1]).days >= 14]
out = pd.DataFrame({'oi7': feat.oi7.reindex(starts), 'p7': feat.p7.reindex(starts), 'f7': f7.reindex(starts),
                    'fwd30': fwd[30].reindex(starts) * 100, 'fwd90': fwd[90].reindex(starts) * 100,
                    'dd30': dd_next.reindex(starts) * 100})
print(out.round(1).to_string())
print('\nlatest:', feat.iloc[-1].round(1).to_dict())
