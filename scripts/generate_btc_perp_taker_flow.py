"""
generate_btc_perp_taker_flow.py
Alphaline Research — BTC Perp Taker Flow: are perp traders hitting the bid or lifting the offer?

Taker flow = market buys minus market sells (what CVD charts show), as a share of volume.
Tested against the usual takes ("spot is buying", "perps are chasing", "OI is building"):
  - Binance perp taker flow over 14 days has led BTC's next 30 days in every year since 2020
    (month-end Spearman ~+0.28). It is a momentum signal: aggressive perp buying → strength,
    aggressive perp selling → weakness. It does not carry to 90 days.
  - Spot taker flow had no edge, and "spot-led good / perp-led bad" did not hold up.
  - Funding and OI-vs-average worked in 2020–23 and faded after 2024 (see research/open_interest).

Panels:
  1. BTC price (log), shaded when the perp flow z-score is above +Z_ON (green) or below −Z_ON (red).
  2. 14-day taker flow, % of volume: Binance BTCUSDT perp (white) and spot (blue).
  3. Perp flow z-score vs. its trailing 365 days.

Data (no API keys): data.binance.vision (perp daily klines, cached in data/taker/),
data-api.binance.vision (spot klines). Both include taker-buy volume.

Writes:
  docs/btc_perp_taker_flow.html
"""

import io
import os
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from alphaline_theme import apply_theme, write_chart, date_long, WHITE, TEXT_3, GREEN, RED_DEEP
from flow_helpers import get_json, get_bytes, hex_to_rgba, shade_runs, forward_stats, stats_compact, pct, ordinal

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

OUTPUT_PATH = os.path.join('docs', 'btc_perp_taker_flow.html')
CACHE = os.path.join('data', 'taker', 'btcusdt_perp_1d.csv')
WINDOW = 14
Z_WIN = 365
Z_ON = 1.0
HORIZON = 30
SHOW_FROM = '2020-09-01'
SPOT_COLOR = '#5B8DEF'
KCOLS = ['open_time', 'o', 'h', 'l', 'c', 'v', 'close_time', 'qv', 'n', 'tbv', 'tbqv', 'ig']


def _zip_klines(url):
    raw = get_bytes(url)
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    x = pd.read_csv(z.open(z.namelist()[0]), header=None)
    if not str(x.iloc[0, 0]).isdigit():          # newer files carry a header row
        x = x.iloc[1:]
    x.columns = KCOLS
    return x


def _frame(x):
    x = x.astype({'open_time': 'int64', 'qv': float, 'tbqv': float, 'c': float})
    out = pd.DataFrame({'date': pd.to_datetime(x['open_time'], unit='ms').dt.normalize(),
                        'close': x['c'], 'quote_vol': x['qv'], 'taker_buy_quote': x['tbqv']})
    return out


def perp_klines():
    """Daily BTCUSDT perp klines from the Binance archive, cached; only missing days are fetched."""
    today = pd.Timestamp.now('UTC').tz_localize(None).normalize()
    old = pd.read_csv(CACHE, parse_dates=['date']) if os.path.exists(CACHE) else pd.DataFrame()
    have = set(old['date']) if len(old) else set()
    start = old['date'].max() + pd.Timedelta(days=1) if len(old) else pd.Timestamp('2019-09-01')
    parts = [old]
    base = 'https://data.binance.vision/data/futures/um'
    for m in pd.period_range(start.to_period('M'), today.to_period('M'), freq='M'):
        whole_month_done = m.end_time.normalize() < today - pd.Timedelta(days=1)
        x = _zip_klines(f'{base}/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-{m}.zip') if whole_month_done else None
        if x is not None:
            parts.append(_frame(x))
            continue
        for d in pd.date_range(max(m.start_time, start), min(m.end_time.normalize(), today - pd.Timedelta(days=1))):
            if d in have:
                continue
            x = _zip_klines(f'{base}/daily/klines/BTCUSDT/1d/BTCUSDT-1d-{d:%Y-%m-%d}.zip')
            if x is not None:
                parts.append(_frame(x))
    # The archive posts each day's file hours after the UTC close: fill the last few days from the
    # live API (may be geo-blocked on US runners; then the archive alone is used).
    try:
        r = get_json('https://fapi.binance.com/fapi/v1/klines',
                     params=dict(symbol='BTCUSDT', interval='1d', limit=10), tries=2, timeout=20)
        parts.append(_frame(pd.DataFrame(r, columns=KCOLS)))
    except Exception as e:  # noqa: BLE001
        print(f'    live API unavailable ({type(e).__name__}); archive only')
    df = pd.concat([p for p in parts if len(p)]).drop_duplicates('date', keep='last').sort_values('date')
    df = df[df['date'] < today]                   # completed UTC days only
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df.set_index('date')


def spot_klines():
    out, start = [], 1567296000000                 # 2019-09-01
    while True:
        r = get_json('https://data-api.binance.vision/api/v3/klines',
                     params=dict(symbol='BTCUSDT', interval='1d', startTime=start, limit=1000))
        if not r:
            break
        out += r
        start = r[-1][0] + 1
        if len(r) < 1000:
            break
    df = _frame(pd.DataFrame(out, columns=KCOLS)).set_index('date')
    today = pd.Timestamp.now('UTC').tz_localize(None).normalize()
    return df[df.index < today]


def flow(df, w=WINDOW):
    net = 2 * df['taker_buy_quote'] - df['quote_vol']
    return net.rolling(w).sum() / df['quote_vol'].rolling(w).sum() * 100


def build():
    print('  Binance perp klines (archive)...')
    perp = perp_klines()
    print(f'    {len(perp)} days to {perp.index.max():%Y-%m-%d}')
    print('  Binance spot klines...')
    spot = spot_klines()
    pf, sf = flow(perp), flow(spot).reindex(perp.index)
    z = (pf - pf.rolling(Z_WIN, min_periods=180).mean()) / pf.rolling(Z_WIN, min_periods=180).std()
    close = spot['close'].reindex(perp.index).fillna(perp['close'])
    return dict(pf=pf, sf=sf, z=z, close=close)


def plot(d):
    pf, sf, z, close = d['pf'], d['sf'], d['z'], d['close']
    show = close.index >= SHOW_FROM
    pf, sf, z, px = pf[show], sf[show], z[show], close[show]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.44, 0.28, 0.28],
                        vertical_spacing=0.035)
    lab = z.map(lambda v: None if pd.isna(v) else 'buy' if v > Z_ON else 'sell' if v < -Z_ON else None)
    shade_runs(fig, lab, {'buy': hex_to_rgba(GREEN, 0.20), 'sell': hex_to_rgba(RED_DEEP, 0.20)})

    fig.add_trace(go.Scatter(x=px.index, y=px, name='BTC Price', line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%b %-d, %Y} · BTC $%{y:,.0f}<extra></extra>'), row=1, col=1)

    fig.add_trace(go.Scatter(x=sf.index, y=sf, name=f'Spot taker flow ({WINDOW}d)',
                             line=dict(color=SPOT_COLOR, width=1), opacity=0.8,
                             hovertemplate=f'%{{x|%b %-d, %Y}} · Spot {WINDOW}d %{{y:+.2f}}% of volume<extra></extra>'),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=pf.index, y=pf, name=f'Perp taker flow ({WINDOW}d)',
                             line=dict(color=WHITE, width=1.4),
                             hovertemplate=f'%{{x|%b %-d, %Y}} · Perp {WINDOW}d %{{y:+.2f}}% of volume<extra></extra>'),
                  row=2, col=1)

    colors = np.where(z > Z_ON, GREEN, np.where(z < -Z_ON, RED_DEEP, TEXT_3))
    fig.add_trace(go.Bar(x=z.index, y=z, name='Perp flow z-score (vs 1y)', marker=dict(color=colors, line_width=0),
                         showlegend=False,
                         hovertemplate='%{x|%b %-d, %Y} · Perp flow z %{y:+.2f}σ<extra></extra>'), row=3, col=1)
    for r in (2, 3):
        fig.add_hline(y=0, line=dict(color=TEXT_3, width=1, dash='dot'), row=r, col=1)
    for y in (Z_ON, -Z_ON):
        fig.add_hline(y=y, line=dict(color=TEXT_3, width=1, dash='dash'), row=3, col=1)

    for name, c in ((f'Perp buyers in control (z > +{Z_ON:.0f}σ)', GREEN),
                    (f'Perp sellers in control (z < −{Z_ON:.0f}σ)', RED_DEEP)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name,
                                 marker=dict(symbol='square', size=12, color=hex_to_rgba(c, 0.45))), row=1, col=1)

    apply_theme(fig)
    fig.update_layout(bargap=0)
    fig.update_yaxes(type='log', title_text='BTC (log)', tickprefix='$', tickformat=',.0f', row=1, col=1)
    fig.update_yaxes(title_text='Net taker (% vol)', ticksuffix='%', tickformat='.1f', row=2, col=1)
    fig.update_yaxes(title_text='Perp z (σ)', tickformat='.1f', row=3, col=1)

    # ── header ──
    full_z, full_pf = d['z'].dropna(), d['pf']
    last = pf.index[-1]
    zl, pl, sl = z.iloc[-1], pf.iloc[-1], sf.iloc[-1]
    pctile = (full_z < zl).mean() * 100
    state = ('Perp buyers in control' if zl > Z_ON else 'Perp sellers in control' if zl < -Z_ON else 'Neutral')
    subtitle = (f'<b>Perp {WINDOW}d taker flow {pct(pl, 2)}</b> of volume · z {zl:+.2f}σ vs 1y '
                f'({ordinal(pctile)} percentile) · spot {pct(sl, 2)} · {state} · to {date_long(last)}')

    c = d['close']
    fwd = c.shift(-HORIZON) / c - 1
    me = pd.DataFrame({'x': full_pf, 'f': fwd}).resample('ME').last().dropna()
    rho = stats.spearmanr(me.x, me.f)[0]
    yrs = me.groupby(me.index.year).apply(lambda g: stats.spearmanr(g.x, g.f)[0] if len(g) > 3 else np.nan).dropna()
    s_buy = forward_stats(c, (d['z'] > Z_ON), HORIZON)
    s_sell = forward_stats(c, (d['z'] < -Z_ON), HORIZON)
    analysis = (f'Month-end perp flow vs. BTC\'s next 30 days: Spearman {rho:+.2f}, positive in '
                f'{int((yrs > 0).sum())} of {len(yrs)} years. '
                + stats_compact(HORIZON, [(f'z > +{Z_ON:.0f}σ', s_buy), (f'z < −{Z_ON:.0f}σ', s_sell)])
                + ' Evidence past 30 days is mixed, and spot flow alone showed none.')
    return fig, subtitle, analysis


if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building BTC Perp Taker Flow ===')
    data = build()
    fig, subtitle, analysis = plot(data)
    write_chart(fig, OUTPUT_PATH,
                title='BTC Perp Taker Flow: Who Is Hitting the Market',
                subtitle=subtitle,
                note='Taker flow = market buys minus market sells (the CVD behind "spot is buying / perps are '
                     f'chasing" posts), summed over {WINDOW} days as a % of volume, Binance BTCUSDT. Perp flow '
                     'has worked as a short-term momentum read: aggressive perp buying has led strength and '
                     'aggressive selling weakness over the next month. ' + analysis,
                source='Binance (data.binance.vision)',
                default='3Y', min_plot_height=620)
    print(f'Saved: {OUTPUT_PATH}')
    print(subtitle)
    print(analysis)
