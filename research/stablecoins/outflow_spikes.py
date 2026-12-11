"""
research/stablecoins/outflow_spikes.py
Did the early-Nov 2026 outflow spike lead the drawdown, and do sharp 7-day outflow spikes
(as % of supply) lead BTC drawdowns in general?

Event: 7d net flow as % of supply in its worst 5% since 2020 (first day of each episode,
21-day cooldown). Outcome: BTC return and max drawdown over the next 7 / 14 / 30 days,
against every day (and against a random-date draw for a p-value).
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from data import load  # noqa: E402
from analyze import episodes, DATA_FROM, SIGNAL_FROM  # noqa: E402

pd.set_option('display.width', 220)
RNG = np.random.default_rng(11)


def fwd_stats(px, h):
    """Return to day h, and worst close vs. today's over days 1..h (max drawdown)."""
    ret = (px.shift(-h) / px - 1) * 100
    lows = pd.concat([px.shift(-k) for k in range(1, h + 1)], axis=1).min(axis=1)
    dd = (lows / px - 1) * 100
    return ret, dd


def main():
    d = load()
    d = d[d.index >= DATA_FROM]
    t, px = d['total'], d['btc']
    f7 = (t.diff(7) / t.shift(7) * 100).shift(1)          # known at the prior close
    f7m = ((d['usdt'] + d['usdc']).diff(7) / (d['usdt'] + d['usdc']).shift(7) * 100).shift(1)

    print('=== Oct 15 – Dec 8, 2026: 7d flow (% of supply) vs BTC ===')
    w = pd.DataFrame({'BTC': px, '7d flow %': (t.diff(7) / t.shift(7) * 100).round(2),
                      '7d $B': t.diff(7).round(1), 'USDT 7d $B': d['usdt'].diff(7).round(1),
                      'USDC 7d $B': d['usdc'].diff(7).round(1)})['2026-10-15':]
    w['pctile since 2020'] = w['7d flow %'].map(
        lambda v: round(((t.diff(7) / t.shift(7) * 100)[SIGNAL_FROM:] < v).mean() * 100, 1))
    print(w.iloc[::2].to_string())
    low = w['7d flow %'].idxmin()
    print(f'\nWorst 7d outflow: {low.date()} ({w["7d flow %"][low]:+.2f}%, {w["7d $B"][low]:+.1f}B); '
          f'BTC ${px[low]:,.0f}')
    for h in (7, 14, 30):
        dt = low + pd.Timedelta(days=h)
        if dt <= px.index[-1]:
            print(f'  BTC {h}d later: ${px[dt]:,.0f} ({(px[dt] / px[low] - 1) * 100:+.1f}%)')
    print(f'  BTC low after: ${px[low:].min():,.0f} on {px[low:].idxmin().date()} '
          f'({(px[low:].min() / px[low] - 1) * 100:+.1f}%)')
    pre = (px[low] / px[low - pd.Timedelta(days=14)] - 1) * 100
    print(f'  BTC in the 14 days BEFORE the worst outflow: {pre:+.1f}%')

    for label, flow in (('ALL stablecoins', f7), ('USDT + USDC', f7m)):
        flow = flow[SIGNAL_FROM:]
        thr = flow.quantile(0.05)
        ev = episodes(flow < thr, cooldown=21)
        print(f'\n=== {label}: 7d flow in worst 5% (< {thr:.2f}%) — {len(ev)} episodes ===')
        rows = []
        for h in (7, 14, 30):
            ret, dd = fwd_stats(px, h)
            r_ev, d_ev = ret.reindex(ev).dropna(), dd.reindex(ev).dropna()
            base_r, base_d = ret[SIGNAL_FROM:].dropna(), dd[SIGNAL_FROM:].dropna()
            draws = np.array([np.median(RNG.choice(base_d.values, len(d_ev), replace=False)) for _ in range(5000)])
            rows.append({'h': f'{h}d', 'median ret': round(r_ev.median(), 1), 'up %': round((r_ev > 0).mean() * 100),
                         'median max DD': round(d_ev.median(), 1), 'DD worse than −10%': f'{(d_ev < -10).mean():.0%}',
                         'all days ret': round(base_r.median(), 1), 'all days DD': round(base_d.median(), 1),
                         'all days DD<−10%': f'{(base_d < -10).mean():.0%}',
                         'p (DD)': round((draws <= d_ev.median()).mean(), 3)})
        print(pd.DataFrame(rows).to_string(index=False))
        ret14, dd30 = fwd_stats(px, 14)[0], fwd_stats(px, 30)[1]
        pre14 = (px / px.shift(14) - 1) * 100
        print('  episodes: date · 7d flow · BTC prior 14d · next 14d · max DD 30d')
        for e in ev:
            print(f'   {e.date()}  {flow[e]:+.2f}%  prior {pre14.get(e, np.nan):+6.1f}%  '
                  f'next14 {ret14.get(e, np.nan):+6.1f}%  DD30 {dd30.get(e, np.nan):+6.1f}%')


if __name__ == '__main__' and len(sys.argv) == 1:
    main()


def split_by_prior():
    """Outflow spike with no price drop before it ("unprovoked") vs after a drop ("reactive")."""
    d = load()
    d = d[d.index >= DATA_FROM]
    px = d['btc']
    pre14 = ((px / px.shift(14) - 1) * 100)
    _, dd30 = fwd_stats(px, 30)
    ret30, _ = fwd_stats(px, 30)
    base = dd30[SIGNAL_FROM:].dropna()
    for label, s in (('ALL stablecoins', d['total']), ('USDT + USDC', d['usdt'] + d['usdc'])):
        flow = (s.diff(7) / s.shift(7) * 100).shift(1)[SIGNAL_FROM:]
        ev = episodes(flow < flow.quantile(0.05), cooldown=21)
        print(f'\n=== {label}: outflow spikes split by BTC\'s prior 14 days ===')
        for name, keep in (('unprovoked (prior 14d > −6%)', lambda e: pre14[e] > -6),
                           ('reactive (prior 14d ≤ −6%)', lambda e: pre14[e] <= -6)):
            sel = [e for e in ev if keep(e) and pd.notna(dd30.get(e))]
            v = dd30.reindex(sel)
            r = ret30.reindex(sel)
            draws = np.array([np.median(RNG.choice(base.values, len(v), replace=False)) for _ in range(5000)])
            print(f'  {name}: n {len(v)} · 30d max DD median {v.median():+.1f}% · DD worse than −10% '
                  f'{(v < -10).mean():.0%} · 30d return median {r.median():+.1f}% · p {((draws <= v.median()).mean()):.3f}')
        print(f'  all days: 30d max DD median {base.median():+.1f}% · worse than −10% {(base < -10).mean():.0%}')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'split':
    split_by_prior()
