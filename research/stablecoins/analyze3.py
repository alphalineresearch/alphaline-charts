"""
research/stablecoins/analyze3.py
Round 3: long horizon (180d / 1y / 2y). With 2020–26 data a 1y forward return has only ~6
independent observations, so this is read as cycle case studies, not statistics.

  A. IC at 180 / 365 / 730d for slow features, with effective n (= days / horizon).
  B. Quintiles at 365d — and which calendar windows each quintile actually came from.
  C. Condition tables: every month-end the condition held, BTC 1y later (month-end sampling).
  D. Cycle map: supply peaks / troughs vs BTC peaks / troughs (lead or lag in days).
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from analyze import load, features, fwd, spearman, DATA_FROM, SIGNAL_FROM, z  # noqa: E402

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)


def main():
    d = load()
    d = d[d.index >= DATA_FROM]
    f = features(d)
    t = d['total']
    lssr = np.log(d['btc_mcap'] / t)
    extra = pd.DataFrame({
        'g365': (t / t.shift(365) - 1) * 100,
        'g365_minus_btc365': (np.log(t / t.shift(365)) - np.log(d['btc'] / d['btc'].shift(365))) * 100,
        'ssr_log': lssr,
        'ssr_vs_365d': (lssr - lssr.rolling(365).mean()) * 100,
        'sup_vs_365d': (t / t.rolling(365).mean() - 1) * 100,
        'btc_vs_200d': (d['btc'] / d['btc'].rolling(200).mean() - 1) * 100,
    }).shift(1)[SIGNAL_FROM:]
    f = f.join(extra)
    cols = ['g90', 'g180', 'g365', 'g90_z365', 'sup_dd_ath', 'sup_vs_200d', 'sup_vs_365d', 'ssr_log',
            'ssr_z365', 'ssr_vs_365d', 'g365_minus_btc365', 'div_z', 'btc_vs_200d']

    print('=== A. IC at long horizons (effective n = days / horizon) ===')
    rows = []
    for c in cols:
        r = {'feature': c}
        for h in (180, 365, 730):
            ic, n = spearman(f[c], fwd(d, h))
            r[f'IC{h}'] = round(ic, 2)
            r[f'eff_n{h}'] = round(n / h, 1)
        # stability: 365d IC on signals in 2020–22 vs 2023–25
        r['IC365 2020–22'] = round(spearman(f[c]['2020':'2022'], fwd(d, 365)['2020':'2022'])[0], 2)
        r['IC365 2023–25'] = round(spearman(f[c]['2023':'2025'], fwd(d, 365)['2023':'2025'])[0], 2)
        rows.append(r)
    print(pd.DataFrame(rows).set_index('feature').to_string())

    y365 = (np.exp(fwd(d, 365) / 100) - 1) * 100
    print('\n=== B. Quintiles, 1y forward, with where the days came from ===')
    for c in ('ssr_z365', 'ssr_log', 'sup_dd_ath', 'g365', 'g365_minus_btc365', 'g90_z365'):
        x = f[c]
        m = x.notna() & y365.notna()
        q = pd.qcut(x[m].rank(method='first'), 5, labels=['Q1 low', 'Q2', 'Q3', 'Q4', 'Q5 high'])
        yrs = x[m].groupby(q).apply(lambda s: ', '.join(f'{k}:{v}' for k, v in s.index.year.value_counts().sort_index().items()))
        out = pd.DataFrame({'range': x[m].groupby(q).agg(lambda s: f'{s.min():.1f}…{s.max():.1f}'),
                            '1y median %': y365[m].groupby(q).median().round(0),
                            'hit %': (y365[m].groupby(q).apply(lambda s: (s > 0).mean()) * 100).round(0),
                            'days by year': yrs})
        print(f'\n-- {c}'); print(out.to_string())

    print('\n=== C. Month-end conditions → BTC 1y and 2y later ===')
    me = f.resample('ME').last()
    me_px = d['btc'].resample('ME').last()
    y1 = (me_px.shift(-12) / me_px - 1) * 100
    y2 = (me_px.shift(-24) / me_px - 1) * 100
    conds = {
        'SSR z < −1.5 (dry powder high vs BTC)': me['ssr_z365'] < -1.5,
        'SSR z > +1.5 (dry powder thin vs BTC)': me['ssr_z365'] > 1.5,
        'Supply > 10% below its ATH': me['sup_dd_ath'] < -10,
        'Supply within 1% of ATH': me['sup_dd_ath'] > -1,
        'Supply growth 1y < 0': me['g365'] < 0,
        'Supply growth 1y > 50%': me['g365'] > 50,
        'Supply outgrew BTC over 1y by >50 pts': me['g365_minus_btc365'] > 50,
        'BTC outgrew supply over 1y by >50 pts': me['g365_minus_btc365'] < -50,
    }
    base1, base2 = y1[SIGNAL_FROM:].dropna(), y2[SIGNAL_FROM:].dropna()
    print(f'  all month-ends: 1y median {base1.median():+.0f}% (up {(base1 > 0).mean():.0%}, n {len(base1)}) · '
          f'2y median {base2.median():+.0f}% (n {len(base2)})')
    for name, m in conds.items():
        m = m.reindex(y1.index).fillna(False).astype(bool)
        a, b = y1[m].dropna(), y2[m].dropna()
        months = [x.strftime('%b %y') for x in m[m].index]
        rng = f'{months[0]}…{months[-1]}' if months else ''
        print(f'  {name:42s} 1y median {a.median():+5.0f}% up {(a > 0).mean():4.0%} (n {len(a):2d}) | '
              f'2y {b.median():+5.0f}% (n {len(b):2d}) | {len(months)} months: {", ".join(months)[:140]}')

    print('\n=== D. Cycle map ===')
    for name, s in (('BTC', d['btc']), ('Stablecoin supply', t)):
        s = s[SIGNAL_FROM:]
        # running peak / trough in each cycle phase: 2020–21 up, 2022 down, 2023–25 up, 2025–26 down
        for a, b in (('2021-01-01', '2022-06-30'), ('2022-01-01', '2023-12-31'), ('2024-01-01', '2026-12-31')):
            w = s[a:b]
            print(f'  {name:18s} {a[:4]}–{b[:4]}: peak {w.idxmax():%Y-%m-%d} ({w.max():,.0f}) · '
                  f'trough after peak {w[w.idxmax():].idxmin():%Y-%m-%d} ({w[w.idxmax():].min():,.0f})')
    # supply trough 2022–23 vs BTC trough, and first new supply ATH after trough vs BTC
    lo_t = t['2022-04':'2024-06'].idxmin()
    lo_b = d['btc']['2022-01':'2023-06'].idxmin()
    print(f'  2022 cycle: BTC bottom {lo_b.date()}, supply bottom {lo_t.date()} ({(lo_t - lo_b).days:+d} days)')
    ath = t[t.index > lo_t]
    prev = t[:'2022-06'].max()
    reclaim = ath[ath > prev].index.min()
    print(f'  supply regained its 2022 ATH on {reclaim.date() if pd.notna(reclaim) else "-"}; '
          f'BTC then ${d["btc"].asof(reclaim):,.0f} vs bottom ${d["btc"][lo_b]:,.0f}')
    # supply turning up y/y after a y/y contraction
    g365 = (t / t.shift(365) - 1) * 100
    turn = (g365 > 0) & (g365.shift(1) <= 0)
    for dt in turn[turn][SIGNAL_FROM:].index:
        p0 = d['btc'][dt]
        p1 = d['btc'].asof(dt + pd.Timedelta(days=365)) if dt + pd.Timedelta(days=365) <= d.index[-1] else np.nan
        print(f'  supply y/y growth turned positive {dt.date()}: BTC ${p0:,.0f} → 1y later '
              f'{"$" + format(p1, ",.0f") + f" ({(p1/p0-1)*100:+.0f}%)" if pd.notna(p1) else "n/a"}')

    print('\n=== Now ===')
    print(f.iloc[-1][cols].round(2).to_string())
    print({c: round((f[c].dropna() < f[c].iloc[-1]).mean() * 100) for c in cols})


if __name__ == '__main__':
    main()
