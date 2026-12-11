"""
generate_stablecoin_supply.py
Alphaline Research — Stablecoin Supply: is money entering or leaving crypto?

Net minting (supply up) = new dollars arriving on-chain, dry powder for crypto.
Net redemptions (supply down) = dollars cashed out back to the bank.

Panels:
  1. BTC price (log). Green shading while the 30-day net change in total stablecoin supply
     is above +EXPAND_PCT of supply (money arriving), red while it is negative (money leaving).
  2. Supply, $B, stacked: USDT, USDC, all other stablecoins.
  3. 30-day net minting / redemptions, $B, stacked by coin, with the total as a white line.

Data (no API keys): DeFiLlama stablecoins API (circulating supply across all chains, USD value).

Writes:
  docs/stablecoin_supply.html
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from alphaline_theme import (apply_theme, write_chart, date_long, GOLD, WHITE, TEXT_3,
                             GREEN, RED_DEEP)
from flow_helpers import (get_json, fetch_price, hex_to_rgba, shade_runs, forward_stats,
                          stats_line, usd_b, pct, ordinal)

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

OUTPUT_PATH = os.path.join('docs', 'stablecoin_supply.html')
START       = '2020-01-01'   # DeFiLlama misses most supply before mid-2019
WINDOW      = 30
EXPAND_PCT  = 1.0           # 30d growth above this % of supply = money arriving
HORIZON     = 30

USDT_COLOR  = '#2ABF9E'     # Tether green-teal
USDC_COLOR  = '#5B8DEF'     # USDC blue
OTHER_COLOR = GOLD


def _series(url):
    js = get_json(url)
    out = {}
    for r in js:
        tot = r.get('totalCirculatingUSD') or {}
        out[pd.Timestamp(int(r['date']), unit='s').normalize()] = sum(float(v or 0) for v in tot.values())
    return pd.Series(out).sort_index()


def build():
    print('  DeFiLlama stablecoins...')
    base = 'https://stablecoins.llama.fi/stablecoincharts/all'
    total = _series(base)
    usdt = _series(base + '?stablecoin=1')
    usdc = _series(base + '?stablecoin=2')
    df = pd.DataFrame({'total': total, 'usdt': usdt, 'usdc': usdc}).fillna(0.0) / 1e9
    df = df[df.index >= START]
    # today's point is often only part-filled on some chains: drop it if total falls >1% intraday
    if len(df) > 2 and df['total'].iloc[-1] < df['total'].iloc[-2] * 0.99:
        df = df.iloc[:-1]
    df['other'] = (df['total'] - df['usdt'] - df['usdc']).clip(lower=0)
    chg = df.diff(WINDOW)
    print(f'    {len(df)} days to {df.index.max():%Y-%m-%d}, supply ${df["total"].iloc[-1]:,.1f}B')
    px = fetch_price('BTC-USD', START)
    return dict(df=df, chg=chg, px=px)


def plot(d):
    df, chg, px = d['df'], d['chg'], d['px']
    px = px[px.index >= df.index.min()]
    growth = chg['total'] / df['total'].shift(WINDOW) * 100        # % of supply

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.42, 0.26, 0.32],
                        vertical_spacing=0.035)
    lab = growth.map(lambda g: None if pd.isna(g) else 'in' if g > EXPAND_PCT else 'out' if g < 0 else None)
    shade_runs(fig, lab, {'in': hex_to_rgba(GREEN, 0.20), 'out': hex_to_rgba(RED_DEEP, 0.20)})

    fig.add_trace(go.Scatter(x=px.index, y=px, name='BTC Price', line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%b %-d, %Y} · BTC $%{y:,.0f}<extra></extra>'),
                  row=1, col=1)

    # Supply, stacked
    for col, name, c in (('usdt', 'USDT supply', USDT_COLOR), ('usdc', 'USDC supply', USDC_COLOR),
                         ('other', 'Other stablecoins', OTHER_COLOR)):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, stackgroup='supply',
                                 line=dict(color=c, width=0.8), fillcolor=hex_to_rgba(c, 0.55),
                                 customdata=np.c_[df['total']],
                                 hovertemplate=f'%{{x|%b %-d, %Y}} · {name.split(" ")[0]} $%{{y:,.1f}}B '
                                               '(total $%{customdata[0]:,.1f}B)<extra></extra>'),
                      row=2, col=1)

    # 30d net mint / redeem, $B
    for col, name, c in (('usdt', 'USDT 30d net mint', USDT_COLOR), ('usdc', 'USDC 30d net mint', USDC_COLOR),
                         ('other', 'Other 30d net mint', OTHER_COLOR)):
        fig.add_trace(go.Bar(x=chg.index, y=chg[col], name=name, marker=dict(color=c, opacity=0.8),
                             hovertemplate=f'%{{x|%b %-d, %Y}} · {name.split(" ")[0]} 30d %{{y:+,.2f}}B<extra></extra>'),
                      row=3, col=1)
    fig.add_trace(go.Scatter(x=chg.index, y=chg['total'], name='Net stablecoin flow (30d)',
                             line=dict(color=WHITE, width=1.5), customdata=np.c_[growth],
                             hovertemplate='%{x|%b %-d, %Y} · Net 30d $%{y:+,.1f}B '
                                           '(%{customdata[0]:+.1f}% of supply)<extra></extra>'),
                  row=3, col=1)
    fig.add_hline(y=0, line=dict(color=TEXT_3, width=1, dash='dot'), row=3, col=1)

    for name, c in ((f'Money arriving (30d supply growth > {EXPAND_PCT:.0f}%)', GREEN),
                    ('Money leaving (30d supply shrinking)', RED_DEEP)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name,
                                 marker=dict(symbol='square', size=12, color=hex_to_rgba(c, 0.45))),
                      row=1, col=1)

    apply_theme(fig)
    fig.update_layout(barmode='relative', bargap=0)
    fig.update_yaxes(type='log', title_text='BTC (log)', tickprefix='$', tickformat=',.0f', row=1, col=1)
    fig.update_yaxes(title_text='Supply ($B)', tickprefix='$', ticksuffix='B', tickformat=',.0f', row=2, col=1)
    fig.update_yaxes(title_text='30d net mint ($B)', tickprefix='$', ticksuffix='B', tickformat=',.0f', row=3, col=1)

    # ── header + analysis ──
    last = df.index[-1]
    t = df['total'].iloc[-1]
    c7, c30, c90 = (df['total'].iloc[-1] - df['total'].iloc[-1 - n] for n in (7, 30, 90))
    u30, k30 = chg['usdt'].iloc[-1], chg['usdc'].iloc[-1]
    g30 = growth.iloc[-1]
    ann = ((1 + c90 / (t - c90)) ** (365 / 90) - 1) * 100
    pctile = (chg['total'].dropna() < c30).mean() * 100
    state = ('Money arriving' if g30 > EXPAND_PCT else 'Money leaving' if g30 < 0 else 'Slow growth')
    peak, peak_d = df['total'].max(), df['total'].idxmax()
    off_peak = (t / peak - 1) * 100
    peak_txt = ('at a record' if off_peak > -0.5 else
                f'{abs(off_peak):.1f}% below the ${peak:,.1f}B peak ({date_long(peak_d)})')
    subtitle = (f'Stablecoin supply <b>${t:,.1f}B</b>, {peak_txt} · <b>30d net {usd_b(c30)}</b>, '
                f'{pct(g30)} of supply (USDT {usd_b(u30)} · USDC {usd_b(k30)}) · 7d {usd_b(c7)} · '
                f'90d {usd_b(c90)}, {pct(ann, 0)} annualised · {ordinal(pctile)} percentile of 30d flows since 2020 · '
                f'{state} · to {date_long(last)}')

    # Lead or lag? Correlate 30d supply growth with BTC's past and next 30 days.
    close = px.reindex(df.index)
    corr_past = growth.corr(close / close.shift(HORIZON) - 1)
    corr_next = growth.corr(close.shift(-HORIZON) / close - 1)
    st_in = forward_stats(px, (growth > EXPAND_PCT).reindex(px.index), 90)
    st_out = forward_stats(px, (growth < 0).reindex(px.index), 90)
    analysis = (f'History since 2020: 30d supply growth tracks BTC\'s past 30 days (correlation {corr_past:.2f}) '
                f'more than its next 30 ({corr_next:.2f}), so it confirms a trend rather than calls it. ')
    if st_in and st_out:
        analysis += (f'BTC\'s next-90d median was {pct(st_in["median"])} after supply growth above {EXPAND_PCT:.0f}% '
                     f'and {pct(st_out["median"])} after shrinking supply ({pct(st_in["base_median"])} on all days).')
    return fig, subtitle, analysis


if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building Stablecoin Supply ===')
    data = build()
    fig, subtitle, analysis = plot(data)
    write_chart(fig, OUTPUT_PATH,
                title='Stablecoin Supply & Net Minting',
                subtitle=subtitle,
                note='Circulating supply of all USD-and-other pegged stablecoins across every chain. A 30-day rise = '
                     'net minting (dollars coming on-chain, dry powder for crypto); a fall = net redemptions '
                     '(dollars cashed back out). ' + analysis,
                source='DeFiLlama · Yahoo Finance',
                default='All', min_plot_height=620)
    print(f'Saved: {OUTPUT_PATH}')
    print(subtitle)
    print(analysis)
