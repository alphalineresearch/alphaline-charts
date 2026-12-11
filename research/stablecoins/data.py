"""
research/stablecoins/data.py
Daily stablecoin supply (total, USDT, USDC) from DeFiLlama since 2017 + BTC / ETH closes,
cached to research/stablecoins/cache/. Run from the repo root.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from flow_helpers import get_json, fetch_price  # noqa: E402

CACHE = os.path.join('research', 'stablecoins', 'cache')


def _series(url):
    out = {}
    for r in get_json(url):
        tot = r.get('totalCirculatingUSD') or {}
        out[pd.Timestamp(int(r['date']), unit='s').normalize()] = sum(float(v or 0) for v in tot.values())
    return pd.Series(out).sort_index()


def btc_supply(idx):
    """Mined BTC by date from the issuance schedule (≈144 blocks a day); within ~0.1%."""
    anchors = [('2016-07-09', 15_750_000, 12.5), ('2020-05-11', 18_375_000, 6.25),
               ('2024-04-20', 19_687_500, 3.125)]
    out = pd.Series(np.nan, index=idx)
    for i, (d, s0, rew) in enumerate(anchors):
        d = pd.Timestamp(d)
        end = pd.Timestamp(anchors[i + 1][0]) if i + 1 < len(anchors) else idx.max() + pd.Timedelta(days=1)
        m = (idx >= d) & (idx < end)
        out[m] = s0 + (idx[m] - d).days * 144 * rew
    return out


def load(refresh=False):
    path = os.path.join(CACHE, 'daily.csv')
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    base = 'https://stablecoins.llama.fi/stablecoincharts/all'
    df = pd.DataFrame({'total': _series(base), 'usdt': _series(base + '?stablecoin=1'),
                       'usdc': _series(base + '?stablecoin=2')}).fillna(0.0) / 1e9
    df = df[df.index >= '2018-01-01']
    df['btc'] = fetch_price('BTC-USD', '2017-01-01').reindex(df.index).ffill()
    df['eth'] = fetch_price('ETH-USD', '2017-01-01').reindex(df.index).ffill()
    df['btc_mcap'] = df['btc'] * btc_supply(df.index) / 1e9
    df = df.dropna()
    os.makedirs(CACHE, exist_ok=True)
    df.to_csv(path)
    return df


if __name__ == '__main__':
    d = load(refresh=True)
    print(d.tail(3), len(d))
