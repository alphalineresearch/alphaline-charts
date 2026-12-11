"""
generate_btc_coinbase_premium.py
Alphaline Research — Coinbase Premium: are US buyers paying up for bitcoin?

Premium = Coinbase BTC-USD ÷ (Binance BTC-USDT × USDT-USD) − 1.
Coinbase is where US institutions and ETF custodians trade spot; Binance is the offshore
benchmark. Positive: US spot buyers are lifting offers harder than offshore (institutional /
US demand). Negative: US selling, or offshore leading the bid.

The USDT-USD adjustment (Coinbase USDT-USD, from Apr 2021; 1.0 before) strips out moves in
Tether's own price, which otherwise show up as a fake premium in stress (e.g. 2022).

The premium's typical size has shrunk ~50x since 2019 (arbitrage got efficient), so a fixed
threshold means nothing across years. Regimes use a z-score instead: the 14-day average premium
against its own trailing 180-day mean and spread. History starts 2019 for the z warm-up; the
chart shows 2020 on (2019 Coinbase–Binance spreads were mostly noise).

Panels:
  1. BTC price (log). Green shading while premium z > +Z_ON (US buyers unusually
     aggressive), red while z < −Z_ON.
  2. Daily premium % (mean of the day's four 6-hour closes) + 14-day average.
  3. Premium z-score (14d avg vs. trailing 180 days).

Data (no API keys): Coinbase Exchange candles; Binance spot klines via data-api.binance.vision
(the public mirror, reachable from US runners).

Writes:
  docs/btc_coinbase_premium.html
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from alphaline_theme import (apply_theme, write_chart, date_long, GOLD, WHITE, TEXT_3,
                             GREEN, RED_DEEP, sigma)
from flow_helpers import (get_json, fetch_price, hex_to_rgba, shade_runs, forward_stats,
                          stats_compact, pct)

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

OUTPUT_PATH = os.path.join('docs', 'btc_coinbase_premium.html')
START       = '2019-01-01'
SHOW_FROM   = '2020-01-01'
AVG_DAYS    = 14
Z_WINDOW    = 180
Z_ON        = 1.0
HORIZONS    = (30, 90)
BAR_CLIP    = 0.3           # % — bar display only; hover keeps the true value
BAR_SEC     = 21600         # 6-hour candles


def fetch_coinbase(product, granularity, start):
    """Coinbase Exchange candles, 300 per call, walked forward. → Series of closes."""
    out = {}
    t0 = pd.Timestamp(start)
    now = pd.Timestamp.utcnow().tz_localize(None)
    step = pd.Timedelta(seconds=granularity * 300)
    while t0 < now:
        t1 = min(t0 + step, now)
        js = get_json(f'https://api.exchange.coinbase.com/products/{product}/candles',
                      dict(granularity=granularity, start=t0.isoformat() + 'Z', end=t1.isoformat() + 'Z'))
        for row in js:              # [time, low, high, open, close, volume]
            out[pd.Timestamp(row[0], unit='s')] = float(row[4])
        t0 = t1
        time.sleep(0.12)
    return pd.Series(out).sort_index()


def fetch_binance(symbol, interval, start):
    out = {}
    t = int(pd.Timestamp(start).value // 1_000_000)
    while True:
        js = get_json('https://data-api.binance.vision/api/v3/klines',
                      dict(symbol=symbol, interval=interval, startTime=t, limit=1000))
        if not js:
            break
        for k in js:
            out[pd.Timestamp(k[0], unit='ms')] = float(k[4])
        if len(js) < 1000:
            break
        t = js[-1][0] + 1
        time.sleep(0.1)
    return pd.Series(out).sort_index()


def build():
    print('  Coinbase BTC-USD (6h)...')
    cb = fetch_coinbase('BTC-USD', BAR_SEC, START)
    print('  Binance BTC-USDT (6h)...')
    bn = fetch_binance('BTCUSDT', '6h', START)
    print('  Coinbase USDT-USD (daily)...')
    usdt = fetch_coinbase('USDT-USD', 86400, '2021-04-01')

    df = pd.DataFrame({'cb': cb, 'bn': bn}).dropna()
    # the bar still forming has a partial close on both: drop it
    df = df[df.index < pd.Timestamp.utcnow().tz_localize(None).floor('6h')]
    day = df.index.normalize()
    u = usdt.reindex(day, method='ffill').fillna(1.0).values
    u = np.where((u > 0.9) & (u < 1.1), u, 1.0)
    df['bn_usd'] = df['bn'] * u
    df['prem'] = (df['cb'] / df['bn_usd'] - 1) * 100
    df['gap'] = df['cb'] - df['bn_usd']
    daily = df.groupby(df.index.normalize()).agg(prem=('prem', 'mean'), gap=('gap', 'mean'), n=('prem', 'size'))
    daily = daily[daily['n'] >= 2]
    daily['avg'] = daily['prem'].rolling(AVG_DAYS, min_periods=AVG_DAYS).mean()
    roll = daily['avg'].rolling(Z_WINDOW, min_periods=90)
    daily['z'] = (daily['avg'] - roll.mean()) / roll.std()
    print(f'    {len(daily)} days, {daily.index.min():%Y-%m-%d} → {daily.index.max():%Y-%m-%d}')
    px = fetch_price('BTC-USD', START)
    return dict(daily=daily, px=px)


def regime(x):
    if pd.isna(x):
        return None
    return 'bid' if x > Z_ON else 'sell' if x < -Z_ON else None


def plot(d):
    full, px_all = d['daily'], d['px']
    dl = full[full.index >= SHOW_FROM]
    px = px_all[px_all.index >= SHOW_FROM]
    prem, avg, z = dl['prem'], dl['avg'], dl['z']

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.48, 0.28, 0.24],
                        vertical_spacing=0.035)
    shade_runs(fig, z.map(regime), {'bid': hex_to_rgba(GREEN, 0.20), 'sell': hex_to_rgba(RED_DEEP, 0.20)})

    fig.add_trace(go.Scatter(x=px.index, y=px, name='BTC Price', line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%b %-d, %Y} · BTC $%{y:,.0f}<extra></extra>'),
                  row=1, col=1)

    lim = BAR_CLIP
    fig.add_trace(go.Bar(x=prem.index, y=prem.clip(-lim, lim), name='Coinbase premium (daily)',
                         marker=dict(color=np.where(prem >= 0, GREEN, RED_DEEP), opacity=0.7),
                         customdata=np.c_[prem, dl['gap']],
                         hovertemplate='%{x|%b %-d, %Y} · Premium %{customdata[0]:+.3f}% '
                                       '($%{customdata[1]:+,.0f})<extra></extra>'),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=avg.index, y=avg, name=f'Coinbase premium ({AVG_DAYS}d avg)',
                             line=dict(color=GOLD, width=1.8),
                             hovertemplate=f'%{{x|%b %-d, %Y}} · {AVG_DAYS}d avg %{{y:+.3f}}%<extra></extra>'),
                  row=2, col=1)
    fig.add_hline(y=0, line=dict(color=TEXT_3, width=1, dash='dot'), row=2, col=1)

    zc = np.where(z > Z_ON, GREEN, np.where(z < -Z_ON, RED_DEEP, '#4E6A86'))
    fig.add_trace(go.Bar(x=z.index, y=z, name='Premium z-score (vs. 180d)', marker=dict(color=zc, opacity=0.8),
                         hovertemplate='%{x|%b %-d, %Y} · Premium z %{y:+.2f}σ<extra></extra>'),
                  row=3, col=1)
    for lvl in (Z_ON, -Z_ON):
        fig.add_hline(y=lvl, line=dict(color=TEXT_3, width=1, dash='dot'), row=3, col=1)

    for name, c in ((f'US buyers unusually aggressive (z > +{Z_ON:.0f}σ)', GREEN),
                    (f'US buyers unusually weak (z < −{Z_ON:.0f}σ)', RED_DEEP)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name,
                                 marker=dict(symbol='square', size=12, color=hex_to_rgba(c, 0.45))),
                      row=1, col=1)

    apply_theme(fig)
    fig.update_layout(bargap=0)
    fig.update_yaxes(type='log', title_text='BTC (log)', tickprefix='$', tickformat=',.0f', row=1, col=1)
    fig.update_yaxes(title_text='Premium (%)', ticksuffix='%', tickformat='.2f', row=2, col=1)
    fig.update_yaxes(title_text='z (180d)', ticksuffix='σ', tickformat='.0f', row=3, col=1)

    # ── header + analysis ──
    a, p1, zz, last = avg.dropna().iloc[-1], prem.iloc[-1], z.dropna().iloc[-1], prem.index[-1]
    streak = 0
    for v in avg.dropna().iloc[::-1]:
        if (v > 0) == (a > 0):
            streak += 1
        else:
            break
    state = ('US buyers unusually aggressive' if zz > Z_ON else
             'US buyers unusually weak' if zz < -Z_ON else 'Normal range')
    gap14 = dl['gap'].rolling(AVG_DAYS).mean().iloc[-1]
    gap_txt = f'(${abs(gap14):,.0f})' if gap14 < 0 else f'+${gap14:,.0f}'
    subtitle = (f'BTC ${px.iloc[-1]:,.0f} · <b>{AVG_DAYS}d Coinbase premium {pct(a, 3)}</b> '
                f'· {gap_txt} per BTC · <b>z {sigma(zz)}</b> vs. 180d · {state} · Latest day {pct(p1, 3)} · '
                f'{AVG_DAYS}d avg {"positive" if a > 0 else "negative"} for {streak} days · to {date_long(last)}')

    close = px_all
    zf = full['z']
    analysis = ' '.join(stats_compact(h, [
        (f'z > +{Z_ON:.0f}σ', forward_stats(close, (zf > Z_ON).reindex(close.index), h)),
        (f'z < −{Z_ON:.0f}σ', forward_stats(close, (zf < -Z_ON).reindex(close.index), h)),
    ]) for h in HORIZONS)
    return fig, subtitle, analysis


if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building BTC Coinbase Premium ===')
    data = build()
    fig, subtitle, analysis = plot(data)
    write_chart(fig, OUTPUT_PATH,
                title='BTC Coinbase Premium',
                subtitle=subtitle,
                note='Coinbase BTC-USD vs. Binance BTC-USDT (adjusted by USDT-USD), daily mean of 6-hour closes. '
                     'Positive = US spot buyers (institutions, ETF-linked flow) paying more than offshore; '
                     'negative = US selling or offshore leading. The premium has shrunk ~50x since 2019 as arbitrage tightened, '
                     'so regimes use its z-score: the 14-day average against its own trailing 180 days. '
                     f'Bars clipped at ±{BAR_CLIP}% for scale; hover shows the true value. '
                     + analysis,
                source='Coinbase Exchange · Binance · Yahoo Finance',
                default='3Y', min_plot_height=520)
    print(f'Saved: {OUTPUT_PATH}')
    print(subtitle)
    print(analysis)
