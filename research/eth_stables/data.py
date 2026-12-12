"""Ethereum-chain stablecoin supply (DeFiLlama) + BTC/ETH weekly closes (Yahoo). Writes cache/weekly.csv, cache/daily.csv"""
import os, requests, pandas as pd, yfinance as yf
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache'); os.makedirs(C, exist_ok=True)
def chain(name):
    js = requests.get(f'https://stablecoins.llama.fi/stablecoincharts/{name}', headers={'User-Agent': 'Mozilla/5.0'}, timeout=60).json()
    return pd.Series({pd.Timestamp(int(r['date']), unit='s').normalize(): sum(float(v or 0) for v in (r.get('totalCirculatingUSD') or {}).values()) for r in js}).sort_index() / 1e9
eth_chain = chain('Ethereum'); tron = chain('Tron')
allc = requests.get('https://stablecoins.llama.fi/stablecoincharts/all', headers={'User-Agent': 'Mozilla/5.0'}, timeout=60).json()
total = pd.Series({pd.Timestamp(int(r['date']), unit='s').normalize(): sum(float(v or 0) for v in (r.get('totalCirculatingUSD') or {}).values()) for r in allc}).sort_index() / 1e9
def px(t):
    x = yf.download(t, start='2017-01-01', progress=False, auto_adjust=False)
    if isinstance(x.columns, pd.MultiIndex): x.columns = x.columns.get_level_values(0)
    s = x['Close']; s.index = pd.to_datetime(s.index).tz_localize(None).normalize(); return s
d = pd.DataFrame({'eth_chain': eth_chain, 'tron': tron, 'total': total, 'btc': px('BTC-USD'), 'eth': px('ETH-USD')})
d = d[d.index >= '2017-06-01']
today = pd.Timestamp.today().normalize()
d = d[d.index < today]
d.to_csv(os.path.join(C, 'daily.csv'))
print(d.resample('QE').last().round(1).to_string())
print(d.tail(3))
