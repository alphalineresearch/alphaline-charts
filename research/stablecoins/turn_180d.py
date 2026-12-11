"""
research/stablecoins/turn_180d.py
Did the 180-day net flow (% of supply) bottoming and turning up mark the end of the bear?
And was the Nov 2022 spike new money or a rotation between stablecoins?

  A. Each bear (2018 via CoinMetrics, 2022 via DeFiLlama, 2025–26 live): BTC top / bottom,
     180d-flow trough, and when simple "turn" rules fired, with BTC price then and after.
  B. Every time each turn rule fired over the full histories: real turns vs false starts.
  C. Nov 2022: daily-path breakdown of 30d flows into USDT, USDC, BUSD and the rest.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
sys.path.insert(0, 'scripts')
from data import load as load_llama  # noqa: E402
from early_cycle import load as load_cm  # noqa: E402
from flow_helpers import get_json  # noqa: E402

pd.set_option('display.width', 220)
W = 180


def flow(total, w=W):
    return (total / total.shift(w) - 1) * 100


def turn_rules(f):
    """Signals on the 180d flow (all known on the day): f is % of supply."""
    trough = f.rolling(365, min_periods=1).min()
    rules = {
        'off its 1y low by 3 pts, while negative': (f < 0) & (f - trough >= 3),
        'off its 1y low by 5 pts, while negative': (f < 0) & (f - trough >= 5),
        '30d change in 180d flow > 0 for 30 days, while < −5%':
            (f < -5) & ((f.diff(30) > 0).rolling(30).sum() == 30),
        'crosses back above 0': (f > 0) & (f.shift(1) <= 0),
    }
    return rules


def first_dates(mask, cooldown=180):
    out, last = [], None
    for dt in mask[mask.fillna(False)].index:
        if last is None or (dt - last).days > cooldown:
            out.append(dt)
        last = dt
    return out


def describe(dt, px):
    p0 = px.asof(dt)
    parts = [f'BTC ${p0:,.0f}']
    for h in (180, 365):
        t1 = dt + pd.Timedelta(days=h)
        if t1 <= px.index[-1]:
            parts.append(f'{h}d {(px.asof(t1) / p0 - 1) * 100:+.0f}%')
    return ' · '.join(parts)


def main():
    ll = load_llama()
    cm = load_cm()
    btc = ll['btc'].combine_first(cm['btc'])
    series = {
        '2018 bear (CoinMetrics)': (flow(cm['total'])['2018-06-01':'2020-06-30'], '2017-12-01', '2019-06-30'),
        '2022 bear (DeFiLlama)': (flow(ll['total'])['2021-06-01':'2024-12-31'], '2021-10-01', '2023-06-30'),
        '2025–26 bear (DeFiLlama)': (flow(ll['total'])['2025-06-01':], '2025-06-01', '2026-12-31'),
    }
    print('=== A. Cycle timing ===')
    for name, (f, a, b) in series.items():
        p = btc[a:b]
        top, bot = p.idxmax(), p[p.idxmax():].idxmin()
        fl = f[a:]
        tr = fl.idxmin()
        print(f'\n-- {name}')
        print(f'  BTC top {top.date()} ${p[top]:,.0f} → bottom {bot.date()} ${p[bot]:,.0f}')
        print(f'  180d flow trough {tr.date()} {fl[tr]:+.1f}% ({(tr - bot).days:+d} days vs BTC bottom); '
              f'BTC then ${btc.asof(tr):,.0f} ({(btc.asof(tr) / p[bot] - 1) * 100:+.0f}% above the low)')
        print(f'  180d flow now/at end: {fl.iloc[-1]:+.1f}%')
        for rule, m in turn_rules(fl).items():
            ds = [x for x in first_dates(m) if x >= pd.Timestamp(a)]
            if not ds:
                print(f'   {rule:52s}: not fired')
                continue
            x = ds[0]
            print(f'   {rule:52s}: {x.date()} ({(x - bot).days:+d}d vs bottom) · {describe(x, btc)}')

    print('\n=== B. Every firing over the full histories (false starts?) ===')
    for name, f in (('CoinMetrics 2018–20', flow(cm['total'])['2018-06-01':'2020-12-31']),
                    ('DeFiLlama 2020–26', flow(ll['total'])['2020-01-01':])):
        print(f'\n-- {name}')
        for rule, m in turn_rules(f).items():
            ds = first_dates(m)
            print(f'   {rule}: ' + ('; '.join(f'{x.date()} ({describe(x, btc)})' for x in ds) or 'none'))

    print('\n=== C. Oct 2022 – Jan 2023: who minted, who redeemed (30d, $B) ===')
    busd = {}
    for r in get_json('https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=4'):
        busd[pd.Timestamp(int(r['date']), unit='s').normalize()] = sum(
            float(v or 0) for v in (r.get('totalCirculatingUSD') or {}).values()) / 1e9
    ll['busd'] = pd.Series(busd).reindex(ll.index).fillna(0)
    ll['rest'] = ll['total'] - ll['usdt'] - ll['usdc'] - ll['busd']
    c = ll[['total', 'usdt', 'usdc', 'busd', 'rest']].diff(30)['2022-10-01':'2023-01-31']
    c['total % supply'] = (ll['total'].diff(30) / ll['total'].shift(30) * 100)['2022-10-01':'2023-01-31']
    c['USDT % supply'] = (ll['usdt'].diff(30) / ll['total'].shift(30) * 100)['2022-10-01':'2023-01-31']
    c['BTC'] = ll['btc']['2022-10-01':'2023-01-31']
    print(c.iloc[::5].round(2).to_string())
    pk = c['USDT % supply'].idxmax()
    print(f'\nUSDT 30d peak {pk.date()}: USDT {c["usdt"][pk]:+.1f}B · USDC {c["usdc"][pk]:+.1f}B · '
          f'BUSD {c["busd"][pk]:+.1f}B · rest {c["rest"][pk]:+.1f}B · total {c["total"][pk]:+.1f}B')


if __name__ == '__main__':
    main()
