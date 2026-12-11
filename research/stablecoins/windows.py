"""
research/stablecoins/windows.py
Net flow as % of supply over different look-back windows (14d … 365d) vs BTC forward returns
(30d … 365d). Which window, if any, carries information — and is it the same in both halves?

  A. Rank-IC grid: window × horizon, full sample, plus each half (2020–22 / 2023–26) and bear-only
     (BTC below its 200d MA). Effective n = days / horizon, so long horizons are thin.
  B. Deepest outflows per window (worst 10% of readings, first day of each episode, cooldown =
     window): BTC 90d / 180d / 365d later, vs all days.
  C. Where each window reads today.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from data import load  # noqa: E402
from analyze import spearman, episodes, DATA_FROM, SIGNAL_FROM  # noqa: E402

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 40)
WINDOWS = (14, 30, 60, 90, 120, 180, 270, 365)
HORIZONS = (30, 90, 180, 365)


def main():
    d = load()
    d = d[d.index >= '2019-01-01']          # 365d window needs a year of history before 2020
    t, px = d['total'], d['btc']
    flows = {w: (t / t.shift(w) - 1).mul(100).shift(1)[SIGNAL_FROM:] for w in WINDOWS}
    fwd = {h: np.log(px.shift(-h) / px).mul(100) for h in HORIZONS}
    bear = (px < px.rolling(200).mean()).shift(1)[SIGNAL_FROM:]
    halves = (('2020–22', '2020', '2022'), ('2023–26', '2023', '2026'))

    print('=== A. Rank IC: flow window (rows) × BTC forward horizon (cols) ===')
    for label, sel in [('all', None)] + [(h[0], h) for h in halves] + [('bear only', 'bear')]:
        grid = {}
        for w, f in flows.items():
            row = {}
            for h, y in fwd.items():
                if sel is None:
                    ic, n = spearman(f, y)
                elif sel == 'bear':
                    ic, n = spearman(f[bear == True], y)  # noqa: E712
                else:
                    ic, n = spearman(f[sel[1]:sel[2]], y)
                row[f'{h}d'] = f'{ic:+.2f}' + ('' if n / h >= 3 else '*')
            grid[f'{w}d flow'] = row
        print(f'\n-- {label}   (* = fewer than 3 independent periods)')
        print(pd.DataFrame(grid).T.to_string())

    print('\n=== B. Deepest outflows (worst 10% of each window), BTC later ===')
    simple = {h: (px.shift(-h) / px - 1).mul(100) for h in HORIZONS}
    base = {h: simple[h][SIGNAL_FROM:].dropna() for h in HORIZONS}
    print('  all days: ' + ' · '.join(f'{h}d median {base[h].median():+.0f}% up {(base[h] > 0).mean():.0%}' for h in HORIZONS))
    for w, f in flows.items():
        thr = f.quantile(0.10)
        ev = episodes(f < thr, cooldown=w)
        parts = []
        for h in (90, 180, 365):
            v = simple[h].reindex(ev).dropna()
            parts.append(f'{h}d {v.median():+5.0f}% up {(v > 0).mean():4.0%} (n {len(v)})' if len(v) else f'{h}d n/a')
        print(f'  {w:3d}d flow < {thr:+5.1f}%: {len(ev)} episodes [{", ".join(e.strftime("%b %y") for e in ev)}]')
        print(f'        ' + ' · '.join(parts))

    print('\n=== C. Today ===')
    for w, f in flows.items():
        v = f.iloc[-1]
        pct = (f.dropna() < v).mean() * 100
        since22 = (f['2022':].dropna() < v).mean() * 100
        worst = f.idxmin()
        print(f'  {w:3d}d: {v:+6.2f}% of supply · {pct:4.1f} pctile since 2020 · {since22:4.1f} since 2022 · '
              f'record {f.min():+.1f}% ({worst:%b %Y})')


if __name__ == '__main__':
    main()
