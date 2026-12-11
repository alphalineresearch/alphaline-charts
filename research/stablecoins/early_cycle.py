"""
research/stablecoins/early_cycle.py
A second bear market for the 180-day-flow test: 2018 from CoinMetrics community data
(DeFiLlama misses most supply before mid-2019).

CoinMetrics' SplyCur counts tokens issued, which for USDT includes Tether's own treasury
holdings; that is fine for 2018 (burns happened from the treasury on Omni) but not for recent
years, so it is used only for 2017–2020.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from flow_helpers import get_json, fetch_price  # noqa: E402

CACHE = os.path.join('research', 'stablecoins', 'cache', 'coinmetrics_2017_2020.csv')
ASSETS = ['usdt', 'usdc', 'tusd', 'pax', 'gusd', 'dai', 'sai', 'busd', 'husd']


def load():
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)
    rows, url = [], 'https://community-api.coinmetrics.io/v4/timeseries/asset-metrics'
    params = dict(assets=','.join(ASSETS), metrics='SplyCur', frequency='1d',
                  start_time='2017-06-01', end_time='2020-12-31', page_size=10000)
    while url:
        js = get_json(url, params)
        rows += js.get('data', [])
        url, params = js.get('next_page_url'), None
    df = pd.DataFrame(rows)
    df['time'] = pd.to_datetime(df['time']).dt.tz_convert(None).dt.normalize()
    df['SplyCur'] = df['SplyCur'].astype(float) / 1e9
    wide = df.pivot_table(index='time', columns='asset', values='SplyCur').fillna(0.0)
    wide['total'] = wide.sum(axis=1)
    wide['btc'] = fetch_price('BTC-USD', '2017-01-01').reindex(wide.index).ffill()
    wide.to_csv(CACHE)
    return wide


if __name__ == '__main__':
    d = load()
    print(d[['usdt', 'total', 'btc']].resample('QE').last().round(2).to_string())
