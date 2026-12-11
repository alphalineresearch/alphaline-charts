"""Spot vs perp taker flow (CVD) on Binance: does 'spot is buying' or 'perps are going long' predict BTC?"""
import io, os, zipfile, time
import numpy as np, pandas as pd, requests
from scipy import stats
UA = {'User-Agent': 'Mozilla/5.0'}
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
COLS = ['open_time','o','h','l','c','v','close_time','qv','n','tbv','tbqv','ig']

def spot():
    out, start = [], 1577836800000
    while True:
        r = requests.get('https://data-api.binance.vision/api/v3/klines', headers=UA, timeout=30,
                         params=dict(symbol='BTCUSDT', interval='1d', startTime=start, limit=1000)).json()
        if not r: break
        out += r; start = r[-1][0] + 1
        if len(r) < 1000: break
    return pd.DataFrame(out, columns=COLS)

def perp():
    parts = []
    for m in pd.period_range('2020-01', pd.Timestamp.today().to_period('M'), freq='M'):
        url = f'https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-{m}.zip'
        r = requests.get(url, headers=UA, timeout=30)
        if r.status_code != 200: continue
        z = zipfile.ZipFile(io.BytesIO(r.content)); x = pd.read_csv(z.open(z.namelist()[0]), header=None)
        if not str(x.iloc[0, 0]).isdigit(): x = x.iloc[1:]
        x.columns = COLS; parts.append(x)
    # current month from daily files
    for d in pd.date_range(pd.Timestamp.today().to_period('M').start_time, pd.Timestamp.today().normalize() - pd.Timedelta(days=1)):
        r = requests.get(f'https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1d/BTCUSDT-1d-{d:%Y-%m-%d}.zip', headers=UA, timeout=30)
        if r.status_code != 200: continue
        z = zipfile.ZipFile(io.BytesIO(r.content)); x = pd.read_csv(z.open(z.namelist()[0]), header=None)
        if not str(x.iloc[0, 0]).isdigit(): x = x.iloc[1:]
        x.columns = COLS; parts.append(x)
    return pd.concat(parts)

def prep(x, name):
    x = x.astype({'open_time': 'int64', 'qv': float, 'tbqv': float, 'c': float})
    x.index = pd.to_datetime(x.open_time, unit='ms').dt.normalize()
    x = x[~x.index.duplicated()]
    return pd.DataFrame({f'{name}_net': 2 * x.tbqv - x.qv, f'{name}_vol': x.qv, f'{name}_c': x.c})

fn = os.path.join(C, 'cvd.csv')
if not os.path.exists(fn):
    pd.concat([prep(spot(), 'spot'), prep(perp(), 'perp')], axis=1).to_csv(fn)
d = pd.read_csv(fn, index_col=0, parse_dates=True).dropna()
d = d.iloc[:-1] if d.index[-1] >= pd.Timestamp.today().normalize() else d
c = d.spot_c
print(d.index.min(), d.index.max(), len(d))
fwd = {h: c.shift(-h) / c - 1 for h in (7, 30, 90)}
f = pd.DataFrame(index=d.index)
for w in (7, 30):
    f[f'spot{w}'] = d.spot_net.rolling(w).sum() / d.spot_vol.rolling(w).sum() * 100   # % of volume, taker imbalance
    f[f'perp{w}'] = d.perp_net.rolling(w).sum() / d.perp_vol.rolling(w).sum() * 100
    f[f'gap{w}'] = f[f'spot{w}'] - f[f'perp{w}']                                     # spot-led minus perp-led
    f[f'p{w}'] = c.pct_change(w) * 100
for start in ('2020', '2024'):
    sub = f[f.index >= start]
    t = pd.DataFrame({k: v for k, v in fwd.items()}).reindex(sub.index)
    print(f'\n-- spearman from {start}'); print(pd.concat([sub, t], axis=1).corr('spearman').loc[f.columns, t.columns].round(2).to_string())
    # partial: residual of feature on same-window price change
    for w in (7, 30):
        for k in (f'spot{w}', f'perp{w}', f'gap{w}'):
            s = pd.concat([sub[k], sub[f'p{w}'], t[30], t[90]], axis=1).dropna()
            rk = s.rank(); res = rk.iloc[:, 0] - np.polyval(np.polyfit(rk.iloc[:, 1], rk.iloc[:, 0], 1), rk.iloc[:, 1])
            print(f'   partial {k} | p{w}: fwd30 {stats.spearmanr(res, s.iloc[:,2])[0]:+.2f}  fwd90 {stats.spearmanr(res, s.iloc[:,3])[0]:+.2f}')
# classic setup: price up 7d, spot buying, perp selling (spot-led) vs perp-led
def row(m, lab):
    m = m.fillna(False); return [lab, int(m.sum())] + [round(fwd[h][m].median()*100, 1) for h in (7, 30, 90)] + [round((fwd[30][m] > 0).mean()*100)]
for start in ('2020', '2024'):
    s = f.index >= start
    q = f.gap7.rank(pct=True)
    rows = [row(pd.Series(s, index=f.index), 'all'),
            row((f.p7 > 5) & (q > .8) & s, 'rally, spot-led (gap top 20%)'),
            row((f.p7 > 5) & (q < .2) & s, 'rally, perp-led (gap bottom 20%)'),
            row((f.p7 < -5) & (q > .8) & s, 'selloff, spot buying dip'),
            row((f.p7 < -5) & (q < .2) & s, 'selloff, perps buying dip'),
            row((f.spot7.rank(pct=True) > .9) & s, 'spot 7d taker buy top 10%'),
            row((f.spot7.rank(pct=True) < .1) & s, 'spot 7d taker sell top 10%'),
            row((f.perp7.rank(pct=True) > .9) & s, 'perp 7d taker buy top 10%'),
            row((f.perp7.rank(pct=True) < .1) & s, 'perp 7d taker sell top 10%')]
    print(f'\n-- events from {start}')
    print(pd.DataFrame(rows, columns=['cond', 'n', 'med7', 'med30', 'med90', 'up30']).set_index('cond').to_string())
print('\nlatest', f.iloc[-1].round(2).to_dict())
