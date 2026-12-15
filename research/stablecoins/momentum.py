"""Stablecoin supply momentum turns: does 30d/90d supply growth turning up from a trough lead BTC?
Checks lead vs lag (BTC's move before the turn), event stats vs base, monthly non-overlapping IC,
and partial IC controlling BTC's own momentum."""
import numpy as np, pandas as pd
from scipy import stats
import sys, os; sys.path.insert(0, os.path.abspath('../../scripts')); from data import load
d = load()
d = d[d.index >= '2020-01-01']
d = d[d.index < pd.Timestamp.today().normalize()]
s, c = d.total, d.btc
fwd = {h: c.shift(-h) / c - 1 for h in (14, 30, 60, 90)}
past30 = c / c.shift(30) - 1
g = {w: s.pct_change(w) * 100 for w in (30, 60, 90)}           # % of supply
acc = {w: g[w] - g[w].shift(14) for w in g}                    # 2-week change in growth rate

def summ(m, lab):
    m = m.fillna(False)
    ep = m & ~m.shift(1, fill_value=False)
    r = [lab, int(m.sum()), int(ep.sum())]
    for h in (30, 60, 90):
        x = fwd[h][m].dropna(); r += [round(x.median() * 100, 1), round((x > 0).mean() * 100)]
    r += [round(past30[m].median() * 100, 1)]
    return r
cols = ['cond', 'days', 'eps', 'med30', 'up30', 'med60', 'up60', 'med90', 'up90', 'btc_past30']

# turn-up events: growth rose >= T pp off its trailing 60d low, the low was negative (outflows), first day
def turns(w, T, lookback=60):
    lo = g[w].rolling(lookback).min()
    cond = (g[w] - lo >= T) & (lo < 0)
    return cond & ~cond.shift(1, fill_value=False)

for start in ('2020', '2024'):
    sub = pd.Series(d.index >= start, index=d.index)
    rows = [summ(sub, 'all days')]
    for w, T in ((30, 1.0), (30, 2.0), (60, 1.0), (60, 2.0), (90, 1.0), (90, 2.0)):
        ev = turns(w, T) & sub
        # 30-day holding window after each event
        win = ev.astype(int).rolling(1).max().astype(bool)
        rows.append(summ(ev, f'g{w} turn +{T}pp off neg. low (event day)'))
    for w in (30, 90):
        rows.append(summ((acc[w] > 0) & (g[w] < 0) & sub, f'g{w}<0 but accelerating'))
        rows.append(summ((acc[w] < 0) & (g[w] < 0) & sub, f'g{w}<0 and decelerating'))
    print(f'\n===== from {start}'); print(pd.DataFrame(rows, columns=cols).set_index('cond').to_string())

print('\n===== event list: g30 turn +1pp off negative 60d low')
ev = turns(30, 1.0)
out = pd.DataFrame({'g30': g[30][ev], 'low60': g[30].rolling(60).min()[ev], 'btc_past30': past30[ev] * 100,
                    'fwd30': fwd[30][ev] * 100, 'fwd90': fwd[90][ev] * 100}).round(1)
print(out.to_string())

print('\n===== monthly non-overlapping Spearman vs next 30d (raw / partial on BTC past 30d)')
for k, x in [('g30', g[30]), ('g90', g[90]), ('acc30', acc[30]), ('acc90', acc[90])]:
    for start in ('2020', '2024'):
        me = pd.DataFrame({'x': x, 'f': fwd[30], 'p': past30})[lambda z: z.index >= start].resample('ME').last().dropna()
        r, p = stats.spearmanr(me.x, me.f)
        rk = me.rank(); res = rk.x - np.polyval(np.polyfit(rk.p, rk.x, 1), rk.p)
        rp, pp = stats.spearmanr(res, me.f)
        lead = stats.spearmanr(me.x, me.p)[0]
        print(f'  {k:6s} {start}+ n {len(me):2d}: rho {r:+.2f} (p {p:.2f}) | partial {rp:+.2f} (p {pp:.2f}) | corr with BTC past 30d {lead:+.2f}')

print('\n===== current')
for w in (30, 60, 90):
    lo = g[w].rolling(60).min()
    print(f'  g{w} {g[w].iloc[-1]:+.2f}% | 60d low {lo.iloc[-1]:+.2f}% on {g[w].iloc[-60:].idxmin().date()} | off low {g[w].iloc[-1]-lo.iloc[-1]:+.2f}pp | 2wk accel {acc[w].iloc[-1]:+.2f}')
print('  last data', d.index[-1].date())
print(g[30].loc['2026-01-01':].resample('2W').last().round(2).to_string())
