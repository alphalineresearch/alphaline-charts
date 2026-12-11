"""Cache daily BTC perp open interest (in BTC) from Binance USDT-M (data.binance.vision metrics)
and Bybit linear + inverse. Writes cache/oi_daily.csv."""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
os.makedirs(CACHE, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0'}


def binance_day(d):
    fn = os.path.join(CACHE, 'binance', f'{d:%Y-%m-%d}.csv')
    if os.path.exists(fn):
        return pd.read_csv(fn)
    url = f'https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{d:%Y-%m-%d}.zip'
    for i in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            df = pd.read_csv(z.open(z.namelist()[0]))
            df.to_csv(fn, index=False)
            return df
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def binance():
    os.makedirs(os.path.join(CACHE, 'binance'), exist_ok=True)
    days = pd.date_range('2020-09-01', pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1))
    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(binance_day, days) if p is not None and len(p)]
    df = pd.concat(parts)
    df['t'] = pd.to_datetime(df['create_time'])
    df = df.set_index('t').sort_index()
    # end-of-day value (last 5-min print of the UTC day)
    return df['sum_open_interest'].astype(float).resample('D').last().rename('binance')


def bybit(category, symbol):
    out, end = [], int(time.time() * 1000)
    while True:
        r = requests.get('https://api.bybit.com/v5/market/open-interest', headers=UA, timeout=30,
                         params=dict(category=category, symbol=symbol, intervalTime='1d', limit=200, endTime=end)).json()
        rows = r['result']['list']
        if not rows:
            break
        out += rows
        end = int(rows[-1]['timestamp']) - 1
        if len(rows) < 200:
            break
    s = pd.Series({pd.Timestamp(int(x['timestamp']), unit='ms'): float(x['openInterest']) for x in out}).sort_index()
    return s


if __name__ == '__main__':
    import yfinance as yf
    px = yf.download('BTC-USD', start='2020-01-01', progress=False, auto_adjust=False)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    px = px['Close']
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    bl = bybit('linear', 'BTCUSDT').rename('bybit_linear')
    bi = bybit('inverse', 'BTCUSD')                       # in USD contracts
    bi = (bi / px.reindex(bi.index.normalize()).values).rename('bybit_inverse')
    bn = binance()
    df = pd.concat([bn, bl, bi], axis=1)
    df.index = df.index.normalize()
    df = df.groupby(level=0).last()
    df['close'] = px
    df.to_csv(os.path.join(CACHE, 'oi_daily.csv'))
    print(df.describe().T)
    print(df.tail())
    print(df.resample('YE').first())
