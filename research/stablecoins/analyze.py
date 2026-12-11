"""
research/stablecoins/analyze.py
Does stablecoin supply lead BTC? A battery of tests, run from the repo root.

  1. Rank IC (Spearman) of ~20 flow features vs BTC forward returns (7/30/90/180d),
     full sample and three sub-periods, with an overlap-adjusted t-stat (IC·√(N/h)).
  2. The same with BTC's own 30d/90d momentum partialled out — is it just momentum?
  3. Lead/lag cross-correlation: 30d supply growth vs BTC 30d return at lags −120…+120d.
  4. Quintile tables for the strongest features.
  5. Event studies (non-overlapping episodes, 45-day cooldown) against a random-date
     baseline (5,000 draws of the same number of dates) for a p-value.

All features use data up to the prior day (shifted 1) — no look-ahead.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from data import load  # noqa: E402

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
RNG = np.random.default_rng(7)
HORIZONS = (7, 30, 90, 180)
PERIODS = [('2020–21', '2020-01-01', '2021-12-31'), ('2022–23', '2022-01-01', '2023-12-31'),
           ('2024–26', '2024-01-01', '2026-12-31')]
DATA_FROM   = '2019-06-01'   # DeFiLlama misses most supply before mid-2019 (chains not yet tracked)
SIGNAL_FROM = '2020-01-01'   # features need ~6 months of history


def z(x, w=365):
    r = x.rolling(w, min_periods=180)
    return (x - r.mean()) / r.std()


def features(d):
    t, ut, uc = d['total'], d['usdt'], d['usdc']
    btc = d['btc']
    f = pd.DataFrame(index=d.index)
    for n in (7, 14, 30, 60, 90, 180):
        f[f'g{n}'] = (t / t.shift(n) - 1) * 100                      # % supply growth
    f['usdt_g30'] = (ut / ut.shift(30) - 1) * 100
    f['usdc_g30'] = (uc / uc.shift(30) - 1) * 100
    f['g30_z365'] = z(f['g30'])
    f['g90_z365'] = z(f['g90'])
    f['accel_7v30'] = f['g7'] * 30 / 7 - f['g30']                     # weekly pace vs monthly pace
    f['d_g30_14'] = f['g30'] - f['g30'].shift(14)                    # 2nd derivative
    f['d_g30_30'] = f['g30'] - f['g30'].shift(30)
    f['sup_vs_200d'] = (t / t.rolling(200).mean() - 1) * 100
    f['sup_dd_ath'] = (t / t.cummax() - 1) * 100
    lssr = np.log(d['btc_mcap'] / t)                                 # stablecoin supply ratio
    f['ssr_z365'] = z(lssr)
    f['ssr_vs_200d'] = (lssr - lssr.rolling(200).mean()) * 100
    btc30 = (btc / btc.shift(30) - 1) * 100
    f['div_z'] = z(f['g30']) - z(btc30)                              # dry powder vs price
    share = uc / (uc + ut)
    f['usdc_share_d30'] = (share - share.shift(30)) * 100
    f['btc_ret30'] = btc30                                           # controls / reference
    f['btc_ret90'] = (btc / btc.shift(90) - 1) * 100
    return f.shift(1)[SIGNAL_FROM:]                                  # known at the prior close


def fwd(d, h, col='btc'):
    p = d[col]
    return np.log(p.shift(-h) / p) * 100


def spearman(a, b):
    m = a.notna() & b.notna()
    if m.sum() < 60:
        return np.nan, 0
    return a[m].rank().corr(b[m].rank()), int(m.sum())


def resid(y, X):
    """Rank-residualise y on X (OLS on ranks)."""
    m = y.notna() & X.notna().all(axis=1)
    yr, Xr = y[m].rank(), X[m].rank()
    A = np.c_[np.ones(len(Xr)), Xr.values]
    beta, *_ = np.linalg.lstsq(A, yr.values, rcond=None)
    out = pd.Series(np.nan, index=y.index)
    out[m] = yr.values - A @ beta
    return out


def ic_table(f, d, cols, partial=False):
    rows = []
    for c in cols:
        row = {'feature': c}
        for h in HORIZONS:
            y = fwd(d, h)
            x = f[c]
            if partial:
                ctrl = f[['btc_ret30', 'btc_ret90']]
                x, y = resid(x, ctrl), resid(y, ctrl)
            ic, n = spearman(x, y)
            row[f'IC{h}'] = round(ic, 3)
            row[f't{h}'] = round(ic * np.sqrt(n / h), 1) if n else np.nan
        if not partial:
            for lab, a, b in PERIODS:
                ic, _ = spearman(f[c][a:b], fwd(d, 90)[a:b])
                row[f'IC90 {lab}'] = round(ic, 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index('feature')


def quintiles(f, d, c, h=90):
    x, y = f[c], fwd(d, h)
    m = x.notna() & y.notna()
    q = pd.qcut(x[m].rank(method='first'), 5, labels=['Q1 low', 'Q2', 'Q3', 'Q4', 'Q5 high'])
    g = y[m].groupby(q)
    return pd.DataFrame({'range': x[m].groupby(q).agg(lambda s: f'{s.min():.2f}…{s.max():.2f}'),
                         f'median {h}d %': g.median().round(1), 'hit %': (g.apply(lambda s: (s > 0).mean()) * 100).round(0),
                         'days': g.size()})


def episodes(mask, cooldown=45):
    days, last = [], None
    for dt in mask[mask.fillna(False).astype(bool)].index:
        if last is None or (dt - last).days > cooldown:
            days.append(dt)
        last = dt if last is None or (dt - last).days > cooldown else last
    return pd.DatetimeIndex(days)


def event(d, name, mask, cooldown=45):
    ev = episodes(mask, cooldown)
    out = {'signal': name, 'n': len(ev), 'last': ev[-1].date() if len(ev) else None}
    for h in (30, 90, 180):
        y = (np.exp(fwd(d, h) / 100) - 1) * 100
        y = y[SIGNAL_FROM:]
        yv = y.reindex(ev).dropna()
        base = y.dropna()
        if len(yv) < 3:
            out[f'{h}d med'] = np.nan
            continue
        draws = np.array([np.median(RNG.choice(base.values, len(yv), replace=False)) for _ in range(5000)])
        out[f'{h}d med'] = round(yv.median(), 1)
        out[f'{h}d hit'] = round((yv > 0).mean() * 100)
        out[f'{h}d p'] = round(min((draws >= yv.median()).mean(), (draws <= yv.median()).mean()) * 2, 3)
        out[f'{h}d base'] = round(base.median(), 1)
    return out, ev


def main():
    d = load()
    d = d[d.index >= DATA_FROM]
    f = features(d)
    cols = [c for c in f.columns if not c.startswith('btc_')]

    print('\n=== 1. Rank IC vs BTC forward log return (t = IC·√(N/h), overlap-adjusted) ===')
    print(ic_table(f, d, cols + ['btc_ret30', 'btc_ret90']).to_string())

    print('\n=== 2. Partial IC: BTC 30d & 90d momentum removed ===')
    print(ic_table(f, d, cols, partial=True)[[f'IC{h}' for h in HORIZONS] + [f't{h}' for h in HORIZONS]].to_string())

    print('\n=== 3. Lead/lag: corr(30d supply growth at t, BTC 30d return at t+lag) ===')
    g30 = f['g30']
    b30 = np.log(d['btc'] / d['btc'].shift(30))
    ll = {lag: round(g30.corr(b30.shift(-lag)), 3) for lag in range(-120, 121, 15)}
    print('  (negative lag = BTC return BEFORE the supply reading)')
    print('  ' + '  '.join(f'{k:+d}:{v:+.2f}' for k, v in ll.items()))

    print('\n=== 4. Quintiles (90d forward) ===')
    for c in ('ssr_z365', 'g30_z365', 'div_z', 'd_g30_30', 'sup_dd_ath', 'g180'):
        print(f'\n-- {c}'); print(quintiles(f, d, c).to_string())

    print('\n=== 5. Event studies (episodes ≥45d apart; p = two-sided vs random dates) ===')
    g30, g7 = f['g30'], f['g7']
    btc30 = f['btc_ret30']
    tests = {
        '30d flow turns positive after ≥30d negative':
            (g30 > 0) & (g30.shift(1) <= 0) & ((g30.shift(1) <= 0).rolling(30).sum() == 30),
        'Outflow exhaustion: 30d < −1.5% & 7d ≥ 0':
            (g30 < -1.5) & (g7 >= 0),
        'Max drain: 30d flow at 1-yr low':
            (g30 <= g30.rolling(365, min_periods=180).min()) & (g30 < 0),
        'Dry powder: BTC 30d < −15% while supply 30d > +1%':
            (btc30 < -15) & (g30 > 1),
        'Dry powder (any): BTC 30d < −15% & supply 30d ≥ 0':
            (btc30 < -15) & (g30 >= 0),
        'Crash with redemptions: BTC 30d < −15% & supply 30d < 0':
            (btc30 < -15) & (g30 < 0),
        'SSR z < −1.5 (lots of dry powder vs BTC)':
            f['ssr_z365'] < -1.5,
        'SSR z > +1.5 (little dry powder vs BTC)':
            f['ssr_z365'] > 1.5,
        'Minting accelerating: 30d flow up >2pts in 30d':
            f['d_g30_30'] > 2,
        'Minting decelerating: 30d flow down >2pts in 30d':
            f['d_g30_30'] < -2,
        'Supply new ATH after ≥90d without one':
            (d['total'].shift(1) >= d['total'].shift(1).cummax()) &
            ((d['total'].shift(1) >= d['total'].shift(1).cummax()).shift(1).rolling(90).sum() == 0),
        'Supply >5% below ATH':
            f['sup_dd_ath'] < -5,
        'USDC share rising >2pts in 30d':
            f['usdc_share_d30'] > 2,
    }
    rows, evs = [], {}
    for name, m in tests.items():
        r, ev = event(d, name, m)
        rows.append(r)
        evs[name] = ev
    print(pd.DataFrame(rows).set_index('signal').to_string())

    print('\n=== Current readings ===')
    print(f.iloc[-1][cols + ['btc_ret30']].round(2).to_string())
    # where each current reading sits in history
    pct = {c: round((f[c].dropna() < f[c].iloc[-1]).mean() * 100) for c in cols}
    print('percentiles:', pct)
    return d, f, evs


if __name__ == '__main__':
    main()
