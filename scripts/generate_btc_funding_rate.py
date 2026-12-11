"""
generate_btc_funding_rate.py
Alphaline Research — BTC Perpetual Funding Rate (aggregate): who is crowded, longs or shorts?

Funding is what one side of a perpetual swap pays the other to keep the perp near spot.
Positive: longs pay shorts (leverage leaning long). Negative: shorts pay longs; the crowd is
short and a move up forces them to buy back (squeeze-prone).

Panels:
  1. BTC price (log). Green shading while 7-day aggregate funding is below zero (crowd short),
     red while it runs above OVERHEAT_ANN (longs paying up).
  2. Aggregate funding, annualised %, daily bars + 7-day average. Dotted gold line: 10.95%,
     the default rate (0.01% per 8h) venues charge when the perp sits on spot; funding
     pinned there = neutral positioning.

Aggregate = equal-weighted average of the venues reporting that day:
  Binance BTCUSDT (from Sep 2019), Bybit BTCUSDT (from 2020), OKX BTC-USDT-SWAP
  (API keeps ~3 months; the cache builds the rest), Hyperliquid BTC (from 2024).
Each venue's rate is put on a per-hour basis (8h and 1h venues alike), averaged over the
UTC day and annualised (× 24 × 365).

Venue histories are cached in data/funding/ and topped up each run. Binance's and Bybit's
APIs refuse US IPs (GitHub runners): Binance falls back to data.binance.vision monthly files;
a venue that can't be reached just stops adding days until it can.

Writes:
  docs/btc_funding_rate.html
"""

import io
import os
import sys
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from alphaline_theme import (apply_theme, write_chart, date_long, GOLD, GOLD_DIM, WHITE,
                             TEXT_3, GREEN, RED_DEEP, ETH_BLUE)
from flow_helpers import (get_json, get_bytes, fetch_price, hex_to_rgba, shade_runs,
                          forward_stats, stats_compact, pct, ordinal)

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

OUTPUT_PATH = os.path.join('docs', 'btc_funding_rate.html')
CACHE_DIR   = os.path.join('data', 'funding')

BASELINE_ANN = 0.0001 * 3 * 365 * 100      # 0.01% per 8h = 10.95% a year
OVERHEAT_ANN = 30.0                         # 7d aggregate above this = longs overheated
AVG_DAYS     = 7
HORIZON      = 30
HL_START     = '2024-01-01'                 # Hyperliquid before this: tiny, erratic market
MIN_VENUES_TODAY = 2

VENUES = {   # name: (colour for the per-venue line, fetcher defined below)
    'Binance': GOLD,
    'Bybit': '#E8A35C',
    'OKX': ETH_BLUE,
    'Hyperliquid': '#5FC9B8',
}


# ════════════════════════════════════════════
# VENUE FETCHERS — each returns DataFrame[time (UTC, naive), rate (per funding period)]
# ════════════════════════════════════════════
def _ms(ts):
    return int(pd.Timestamp(ts).value // 1_000_000)


def _frame(rows):
    df = pd.DataFrame(rows, columns=['time', 'rate'])
    if df.empty:
        return df
    df['time'] = pd.to_datetime(df['time'].astype('int64'), unit='ms').dt.floor('min')
    df['rate'] = df['rate'].astype(float)
    return df


def fetch_binance(since):
    start = _ms(since) + 1 if since is not None else _ms('2019-09-01')
    rows = []
    try:
        while True:
            js = get_json('https://fapi.binance.com/fapi/v1/fundingRate',
                          dict(symbol='BTCUSDT', startTime=start, limit=1000), tries=2)
            if not js:
                break
            rows += [(r['fundingTime'], r['fundingRate']) for r in js]
            if len(js) < 1000:
                break
            start = js[-1]['fundingTime'] + 1
        return _frame(rows)
    except Exception as e:  # noqa: BLE001  (451 from US IPs)
        print(f'    Binance API unavailable ({e}); using data.binance.vision monthly files')
    rows = []
    m = pd.Timestamp(since or '2019-09-01').to_period('M')
    while m <= pd.Timestamp.utcnow().tz_localize(None).to_period('M'):
        raw = get_bytes('https://data.binance.vision/data/futures/um/monthly/fundingRate/'
                        f'BTCUSDT/BTCUSDT-fundingRate-{m}.zip')
        if raw:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                csv = pd.read_csv(z.open(z.namelist()[0]))
            tcol = [c for c in csv.columns if 'time' in c.lower()][0]
            rcol = [c for c in csv.columns if 'rate' in c.lower() and 'funding' in c.lower()][0]
            rows += list(zip(csv[tcol], csv[rcol]))
        m += 1
    df = _frame(rows)
    return df[df['time'] > pd.Timestamp(since)] if since is not None and not df.empty else df


def fetch_bybit(since):
    stop = _ms(since) if since is not None else 0
    end, rows = None, []
    while True:
        p = dict(category='linear', symbol='BTCUSDT', limit=200)
        if end:
            p['endTime'] = end
        js = get_json('https://api.bybit.com/v5/market/funding/history', p, tries=2)
        lst = js['result']['list']
        if not lst:
            break
        rows += [(int(r['fundingRateTimestamp']), r['fundingRate']) for r in lst]
        oldest = int(lst[-1]['fundingRateTimestamp'])
        if oldest <= stop or len(lst) < 200:
            break
        end = oldest - 1
        time.sleep(0.1)
    df = _frame(rows)
    return df[df['time'] > pd.Timestamp(since)] if since is not None and not df.empty else df


def fetch_okx(since):
    stop = _ms(since) if since is not None else 0
    after, rows = None, []
    while True:
        p = dict(instId='BTC-USDT-SWAP', limit=100)
        if after:
            p['after'] = after
        js = get_json('https://www.okx.com/api/v5/public/funding-rate-history', p, tries=2)
        lst = js.get('data') or []
        if not lst:
            break
        rows += [(int(r['fundingTime']), r.get('realizedRate') or r['fundingRate']) for r in lst]
        oldest = int(lst[-1]['fundingTime'])
        if oldest <= stop:
            break
        after = oldest
        time.sleep(0.15)
    df = _frame(rows)
    return df[df['time'] > pd.Timestamp(since)] if since is not None and not df.empty else df


def fetch_hyperliquid(since):
    start = _ms(since) + 1 if since is not None else _ms(HL_START)
    rows = []
    while True:
        js = get_json('https://api.hyperliquid.xyz/info', method='POST',
                      body=dict(type='fundingHistory', coin='BTC', startTime=start), tries=2)
        if not js:
            break
        rows += [(r['time'], r['fundingRate']) for r in js]
        if len(js) < 500:
            break
        start = js[-1]['time'] + 1
        time.sleep(0.1)
    return _frame(rows)


FETCHERS = dict(Binance=fetch_binance, Bybit=fetch_bybit, OKX=fetch_okx, Hyperliquid=fetch_hyperliquid)


def load_venue(name):
    path = os.path.join(CACHE_DIR, f'btc_{name.lower()}.csv')
    cache = pd.read_csv(path, parse_dates=['time']) if os.path.exists(path) else pd.DataFrame(columns=['time', 'rate'])
    since = cache['time'].max() if len(cache) else None
    try:
        new = FETCHERS[name](since)
        print(f'    {name}: +{len(new)} records')
    except Exception as e:  # noqa: BLE001
        print(f'    {name}: fetch failed ({e}); cache only')
        new = pd.DataFrame(columns=['time', 'rate'])
    df = pd.concat([d for d in (cache, new) if len(d)]) if len(cache) or len(new) else cache
    df['time'] = pd.to_datetime(df['time'])
    df['rate'] = df['rate'].astype(float)
    df = df.drop_duplicates('time').sort_values('time').reset_index(drop=True)
    if len(df):
        os.makedirs(CACHE_DIR, exist_ok=True)
        df.to_csv(path, index=False, date_format='%Y-%m-%d %H:%M:%S')
    return df


def daily_annualised(df):
    """Per-hour rate (rate ÷ hours since the previous funding), averaged by UTC day, × 8760."""
    if df.empty:
        return pd.Series(dtype=float)
    df = df.sort_values('time')
    hrs = df['time'].diff().dt.total_seconds().div(3600)
    hrs = hrs.fillna(hrs.median()).clip(1, 8).round()
    hourly = df['rate'].values / hrs.values
    s = pd.Series(hourly, index=df['time'].dt.normalize())
    return s.groupby(level=0).mean() * 24 * 365 * 100


# ════════════════════════════════════════════
# BUILD
# ════════════════════════════════════════════
def build():
    print('  Fetching funding histories...')
    venues = {}
    for name in VENUES:
        s = daily_annualised(load_venue(name))
        if name == 'Hyperliquid':
            s = s[s.index >= HL_START]
        if len(s):
            venues[name] = s
    v = pd.DataFrame(venues).sort_index()
    count = v.notna().sum(axis=1)
    agg = v.mean(axis=1)
    # the newest day: only once enough venues have printed it
    while len(agg) and count.iloc[-1] < min(MIN_VENUES_TODAY, v.shape[1]):
        agg, count, v = agg.iloc[:-1], count.iloc[:-1], v.iloc[:-1]
    avg = agg.rolling(AVG_DAYS, min_periods=AVG_DAYS).mean()
    v_avg = v.rolling(AVG_DAYS, min_periods=3).mean()
    print('  Fetching BTC price...')
    px = fetch_price('BTC-USD', start=str(agg.index.min().date()))
    return dict(v=v, v_avg=v_avg, agg=agg, avg=avg, count=count, px=px)


def regime(x):
    if pd.isna(x):
        return None
    return 'short' if x < 0 else 'hot' if x > OVERHEAT_ANN else None


# ════════════════════════════════════════════
# CHART
# ════════════════════════════════════════════
def plot(d):
    agg, avg, px = d['agg'], d['avg'], d['px']
    px = px[px.index >= agg.index.min()]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42],
                        vertical_spacing=0.04)

    labels = avg.map(regime)
    shade_runs(fig, labels, {'short': hex_to_rgba(GREEN, 0.20), 'hot': hex_to_rgba(RED_DEEP, 0.20)})

    fig.add_trace(go.Scatter(x=px.index, y=px, name='BTC Price', line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%b %-d, %Y} · BTC $%{y:,.0f}<extra></extra>'),
                  row=1, col=1)

    # Daily bars, coloured by level
    colors = np.where(agg < 0, GREEN, np.where(agg > OVERHEAT_ANN, RED_DEEP, '#4E6A86'))
    per8h = agg / (3 * 365)        # back to % per 8h, the unit traders quote
    fig.add_trace(go.Bar(x=agg.index, y=agg, name='Aggregate funding (daily)',
                         marker=dict(color=colors, opacity=0.75),
                         customdata=np.c_[per8h, d['count'].reindex(agg.index)],
                         hovertemplate='%{x|%b %-d, %Y} · Funding %{y:+.1f}% ann. '
                                       '(%{customdata[0]:+.4f}% per 8h, %{customdata[1]:.0f} venues)<extra></extra>'),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=avg.index, y=avg, name=f'Aggregate funding ({AVG_DAYS}d avg)',
                             line=dict(color=WHITE, width=1.6),
                             hovertemplate=f'%{{x|%b %-d, %Y}} · {AVG_DAYS}d avg %{{y:+.1f}}% ann.<extra></extra>'),
                  row=2, col=1)
    for name, s in d['v_avg'].items():
        fig.add_trace(go.Scatter(x=s.index, y=s, name=f'{name} ({AVG_DAYS}d)', visible='legendonly',
                                 line=dict(color=VENUES[name], width=1.2),
                                 hovertemplate=f'%{{x|%b %-d, %Y}} · {name} %{{y:+.1f}}% ann.<extra></extra>'),
                      row=2, col=1)
    fig.add_hline(y=0, line=dict(color=TEXT_3, width=1, dash='dot'), row=2, col=1)
    fig.add_hline(y=BASELINE_ANN, line=dict(color=GOLD_DIM, width=1, dash='dot'), row=2, col=1,
                  annotation_text='Neutral 10.95% (0.01%/8h)', annotation_position='top right',
                  annotation_font=dict(color=GOLD, size=12))

    for name, c in ((f'Crowd short ({AVG_DAYS}d funding < 0)', GREEN),
                    (f'Longs overheated ({AVG_DAYS}d > {OVERHEAT_ANN:.0f}%)', RED_DEEP)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name,
                                 marker=dict(symbol='square', size=12, color=hex_to_rgba(c, 0.45))),
                      row=1, col=1)

    apply_theme(fig)
    fig.update_layout(bargap=0)
    fig.update_yaxes(type='log', title_text='BTC (log)', tickprefix='$', tickformat=',.0f', row=1, col=1)
    fig.update_yaxes(title_text='Funding (% annualised)', ticksuffix='%', tickformat=',.0f', row=2, col=1)

    # ── header + analysis ──
    a7, a1, last = avg.dropna().iloc[-1], agg.iloc[-1], agg.index[-1]
    state = ('Crowd short: squeeze-prone' if a7 < 0 else
             'Longs overheated' if a7 > OVERHEAT_ANN else
             'Leaning long' if a7 > BASELINE_ANN + 2 else 'Neutral / cool')
    # how long since the 7d average was last below zero
    neg = avg[avg < 0]
    since_neg = f'last below zero {date_long(neg.index[-1])}' if len(neg) and a7 >= 0 else ''
    pctile = (avg.dropna() < a7).mean() * 100
    subtitle = (f'BTC ${px.iloc[-1]:,.0f} · <b>{AVG_DAYS}d aggregate funding {pct(a7)} ann.</b> '
                f'({a7 / (3 * 365):+.4f}% per 8h; {ordinal(pctile)} percentile since 2019) · '
                f'Latest day {pct(a1)} · {state}'
                + (f' · {since_neg}' if since_neg else '')
                + f' · {int(d["count"].iloc[-1])} venues · to {date_long(last)}')

    close = px
    analysis = ' '.join(stats_compact(h, [
        ('funding < 0', forward_stats(close, (avg < 0).reindex(close.index), h)),
        (f'funding > {OVERHEAT_ANN:.0f}%', forward_stats(close, (avg > OVERHEAT_ANN).reindex(close.index), h)),
    ]) for h in (HORIZON, 90))
    return fig, subtitle, analysis


if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building BTC Funding Rate ===')
    data = build()
    fig, subtitle, analysis = plot(data)
    write_chart(fig, OUTPUT_PATH,
                title='BTC Perpetual Funding Rate (Aggregate)',
                subtitle=subtitle,
                note='Funding: what longs pay shorts (positive) or shorts pay longs (negative) to hold perpetual swaps. '
                     'Negative = the crowd is short and a rally forces buy-backs (squeeze fuel); well above 10.95% = '
                     'leveraged longs paying up. Aggregate: equal-weighted average of Binance, Bybit, OKX and Hyperliquid '
                     'BTC perps, daily, annualised. '
                     + analysis,
                source='Binance · Bybit · OKX · Hyperliquid · Yahoo Finance',
                default='3Y', min_plot_height=520)
    print(f'Saved: {OUTPUT_PATH}')
    print(subtitle)
    print(analysis)
