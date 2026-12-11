"""
research/stablecoins/worst_outflows.py
Worst 30d net stablecoin outflows since 2020, one row per episode, split by coin, in $ and %.
Is the Nov–Dec 2026 drain the largest outside a stablecoin blow-up?
"""
import sys

import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from data import load  # noqa: E402

pd.set_option('display.width', 220)


def worst(series, total_base, k=10, gap=45):
    """Lowest 30d values, one per episode (≥ gap days apart)."""
    s = series['2020-01-01':].dropna().sort_values()
    picked = []
    for dt, v in s.items():
        if all(abs((dt - p).days) > gap for p in picked):
            picked.append(dt)
        if len(picked) == k:
            break
    return picked


def main():
    d = load()
    d['other'] = (d['total'] - d['usdt'] - d['usdc']).clip(lower=0)
    d['majors'] = d['usdt'] + d['usdc']
    c30 = d[['total', 'usdt', 'usdc', 'other', 'majors']].diff(30)
    pct = c30['total'] / d['total'].shift(30) * 100
    pct_maj = c30['majors'] / d['majors'].shift(30) * 100

    for label, key, p in (('ALL STABLECOINS', 'total', pct), ('USDT + USDC ONLY', 'majors', pct_maj)):
        print(f'\n=== Worst 30d net flows, {label} ($B) — one row per episode ===')
        rows = []
        for dt in worst(c30[key], d['total']):
            rows.append({'30d ending': dt.date(), 'net $B': round(c30[key][dt], 1),
                         '% of supply': round(p[dt], 1),
                         'USDT': round(c30['usdt'][dt], 1), 'USDC': round(c30['usdc'][dt], 1),
                         'other': round(c30['other'][dt], 1),
                         'BTC 30d %': round((d['btc'][dt] / d['btc'].shift(30)[dt] - 1) * 100)})
        print(pd.DataFrame(rows).to_string(index=False))
        print(f'  rank of the current 30d ({c30[key].iloc[-1]:+.1f}B): '
              f'{int((c30[key]["2020":] < c30[key].iloc[-1]).sum()) + 1} of {c30[key]["2020":].notna().sum()} days')
        print(f'  rank of this cycle\'s worst ({c30[key]["2026"].min():+.1f}B on {c30[key]["2026"].idxmin().date()}): '
              f'{int((c30[key]["2020":] < c30[key]["2026"].min()).sum()) + 1}')

    print('\n=== USDT alone: worst 30d ===')
    for dt in worst(c30['usdt'], d['total'], k=6):
        print(f'  {dt.date()}  USDT {c30["usdt"][dt]:+.1f}B ({c30["usdt"][dt] / d["usdt"].shift(30)[dt] * 100:+.1f}%)')
    print('\n=== 90d and 180d net flow, worst episodes (total) ===')
    for n in (90, 180):
        cn = d['total'].diff(n)
        for dt in worst(cn, d['total'], k=4, gap=n):
            print(f'  {n}d to {dt.date()}: {cn[dt]:+.1f}B ({cn[dt] / d["total"].shift(n)[dt] * 100:+.1f}%) '
                  f'USDT {d["usdt"].diff(n)[dt]:+.1f} USDC {d["usdc"].diff(n)[dt]:+.1f}')
        print(f'  {n}d now: {cn.iloc[-1]:+.1f}B')


if __name__ == '__main__':
    main()
