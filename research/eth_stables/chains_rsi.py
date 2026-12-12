import sys, requests, numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, '../../scripts')
from generate_rsi_charts import compute_rsi
UA = {'User-Agent': 'Mozilla/5.0'}
def chain(name):
    js = requests.get(f'https://stablecoins.llama.fi/stablecoincharts/{name}', headers=UA, timeout=60).json()
    return pd.Series({pd.Timestamp(int(r['date']), unit='s').normalize(): sum(float(v or 0) for v in (r.get('totalCirculatingUSD') or {}).values()) for r in js}).sort_index() / 1e9
names = ['Ethereum', 'Tron', 'Solana', 'Base', 'Arbitrum', 'BSC', 'Plasma', 'Aptos', 'Avalanche', 'Polygon', 'Hyperliquid L1', 'Optimism', 'Sui', 'TON', 'Linea', 'Mantle', 'Ink', 'Unichain', 'Stable']
out = {}
for n in names:
    try: out[n] = chain(n)
    except Exception as e: pass
df = pd.DataFrame(out).ffill()
df = df.iloc[:-1]
for a, b in (('2025-12-15', None), ('2026-09-01', None), ('2026-11-10', None)):
    x = (df.iloc[-1] - df.loc[:a].iloc[-1]).sort_values()
    print(f'change since {a} ($B):', x.round(1).to_dict())
print('latest level:', df.iloc[-1].round(1).sort_values(ascending=False).to_dict())
l2 = [c for c in ('Base', 'Arbitrum', 'Optimism', 'Linea', 'Mantle', 'Ink', 'Unichain') if c in df]
eco = df['Ethereum'] + df[l2].sum(axis=1)
print('Ethereum L1+L2s: peak %.1f on %s, now %.1f (%.1f%%), low last 90d %s' % (eco.max(), eco.idxmax().date(), eco.iloc[-1], (eco.iloc[-1]/eco.max()-1)*100, eco.iloc[-90:].idxmin().date()))
print(eco.loc['2026-11-01':].iloc[::4].round(1).to_string())
eco.to_csv('cache/eth_ecosystem.csv')
# weekly RSI lows, full BTC history
x = yf.download('BTC-USD', start='2014-01-01', interval='1wk', progress=False, auto_adjust=False)
if isinstance(x.columns, pd.MultiIndex): x.columns = x.columns.get_level_values(0)
c = x['Close'].dropna(); r14 = compute_rsi(c, 14); r52 = compute_rsi(c, 52)
m = r14 < 30
starts = m & ~m.shift(1, fill_value=False)
print('\nBTC weekly RSI(14) first week below 30:')
for t in starts[starts].index:
    i = c.index.get_loc(t)
    fut = c.iloc[i:i + 53]
    print(f'  {t.date()} rsi14 {r14.iloc[i]:.1f} rsi52 {r52.iloc[i]:.1f} | fwd26w {(c.iloc[min(i+26,len(c)-1)]/c.iloc[i]-1)*100:+6.1f}% fwd52w {(c.iloc[i+52]/c.iloc[i]-1)*100 if i+52 < len(c) else float("nan"):+6.1f}% | further drop to low {(fut.min()/c.iloc[i]-1)*100:+6.1f}% in {(fut.idxmin()-t).days}d')
print('52w RSI history lows below 43:', r52[r52 < 43].groupby((r52 >= 43).cumsum()).apply(lambda g: f'{g.index[0].date()}..{g.index[-1].date()} min {g.min():.1f}').tolist())
