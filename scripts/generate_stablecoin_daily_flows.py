"""
generate_stablecoin_daily_flows.py
Alphaline Research — Stablecoin Daily Flows: how each day's mint or redemption builds the 30-day trend.

The 30-day net flow on the Stablecoin Supply chart is just the last 30 daily bars added up.
This chart shows the daily bars and the 30-day sum together, so you can see which days drive it
and what is about to drop out of the window.

Panels:
  1. BTC price (log).
  2. Daily net stablecoin flow, $B (supply change day on day): green = net minting, red = net redemptions.
  3. 30-day net flow, $B = sum of the last 30 daily bars.
  The current 30-day window is shaded across panels 2 and 3.

Data (no API keys): DeFiLlama stablecoins API, Yahoo Finance.

Writes:
  docs/stablecoin_daily_flows.html
"""

import os
import sys
import warnings

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from alphaline_theme import apply_theme, write_chart, date_long, WHITE, TEXT_3, GREEN, RED_DEEP, GOLD
from flow_helpers import hex_to_rgba, usd_b
from generate_stablecoin_supply import build

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

OUTPUT_PATH = os.path.join('docs', 'stablecoin_daily_flows.html')
WINDOW = 30
ROLL   = 7       # how many of the oldest days in the window to report as "rolling off next"
DAILY_CAP = 6.0  # $B: the daily panel is scaled to this; bigger days (UST collapse, May 12 2022: −$16B)
                 # still draw in full but run off the panel, with a label


def plot(d):
    df, px = d['df'], d['px']
    px = px[px.index >= df.index.min()]
    daily = df['total'].diff()
    flow30 = daily.rolling(WINDOW).sum()
    by_coin = df[['usdt', 'usdc', 'other']].diff()

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.34, 0.33, 0.33],
                        vertical_spacing=0.035)

    fig.add_trace(go.Scatter(x=px.index, y=px, name='BTC Price', line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%b %-d, %Y} · BTC $%{y:,.0f}<extra></extra>'),
                  row=1, col=1)

    cd = np.c_[by_coin['usdt'], by_coin['usdc'], by_coin['other'], flow30]
    fig.add_trace(go.Bar(x=daily.index, y=daily, name='Daily net flow',
                         marker=dict(color=np.where(daily >= 0, GREEN, RED_DEEP), line_width=0),
                         customdata=cd, showlegend=False, meta='nofit',
                         hovertemplate='%{x|%b %-d, %Y} · Day $%{y:+,.2f}B '
                                       '(USDT %{customdata[0]:+,.2f} · USDC %{customdata[1]:+,.2f} · '
                                       'Other %{customdata[2]:+,.2f}) · 30d $%{customdata[3]:+,.1f}B<extra></extra>'),
                  row=2, col=1)

    # invisible capped copy the axis fits to, so one outlier day does not flatten the rest
    fig.add_trace(go.Scatter(x=daily.index, y=daily.clip(-DAILY_CAP, DAILY_CAP), mode='lines',
                             line=dict(width=0, color='rgba(0,0,0,0)'), hoverinfo='skip', showlegend=False),
                  row=2, col=1)
    for t, v in daily[daily.abs() > DAILY_CAP].items():
        fig.add_annotation(x=t, y=np.sign(v) * DAILY_CAP * 0.9, xref='x2', yref='y2', text=f'{date_long(t)}: {usd_b(v)}, off scale',
                           showarrow=False, xanchor='left', xshift=6, font=dict(size=12, color=TEXT_3))

    pos, neg = flow30.clip(lower=0), flow30.clip(upper=0)
    for y, c in ((pos, GREEN), (neg, RED_DEEP)):
        fig.add_trace(go.Scatter(x=flow30.index, y=y, fill='tozeroy', mode='lines', showlegend=False,
                                 line=dict(color=c, width=0), fillcolor=hex_to_rgba(c, 0.45),
                                 hoverinfo='skip'), row=3, col=1)
    fig.add_trace(go.Scatter(x=flow30.index, y=flow30, name='30d net flow (sum of last 30 days)',
                             line=dict(color=WHITE, width=1.3),
                             hovertemplate='%{x|%b %-d, %Y} · 30d net $%{y:+,.1f}B<extra></extra>'),
                  row=3, col=1)
    for r in (2, 3):
        fig.add_hline(y=0, line=dict(color=TEXT_3, width=1, dash='dot'), row=r, col=1)

    # shade the current 30-day window in the flow panels
    last = df.index[-1]
    w0 = daily.index[-WINDOW]
    for r in (2, 3):
        fig.add_vrect(x0=w0, x1=last, fillcolor=hex_to_rgba(GOLD, 0.08), line_width=0, layer='below',
                      row=r, col=1)

    # legend keys
    for name, c in (('Net minting (day)', GREEN), ('Net redemptions (day)', RED_DEEP),
                    ('Current 30-day window', GOLD)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name,
                                 marker=dict(symbol='square', size=12,
                                             color=hex_to_rgba(c, 0.35 if c == GOLD else 0.9))),
                      row=2, col=1)

    apply_theme(fig)
    fig.update_layout(bargap=0)
    fig.update_yaxes(type='log', title_text='BTC (log)', tickprefix='$', tickformat=',.0f', row=1, col=1)
    fig.update_yaxes(title_text='Daily net ($B)', tickprefix='$', ticksuffix='B', tickformat=',.1f', row=2, col=1)
    fig.update_yaxes(title_text='30d net ($B)', tickprefix='$', ticksuffix='B', tickformat=',.0f', row=3, col=1)

    # ── header ──
    win = daily.iloc[-WINDOW:]
    d1, d7, d30 = daily.iloc[-1], daily.iloc[-7:].sum(), flow30.iloc[-1]
    up_days = int((win > 0).sum())
    sign = np.sign(daily.iloc[::-1])
    streak = int((sign == sign.iloc[0]).cumprod().sum())
    streak_txt = f'{streak} straight day{"s" if streak != 1 else ""} of {"minting" if d1 > 0 else "redemptions"}'
    roll = win.iloc[:ROLL].sum()                 # oldest days, next to leave the window
    prev7 = daily.iloc[-14:-7].sum()
    subtitle = (f'Today {usd_b(d1)} · {streak_txt} · 7d {usd_b(d7)} vs. {usd_b(prev7)} the week before · '
                f'<b>30d net {usd_b(d30)}</b>, {up_days} of {WINDOW} days positive · '
                f'next {ROLL} days to roll off the window: {usd_b(roll)} · to {date_long(last)}')

    flat = d30 - roll
    note = ('Each bar is one day\'s change in total stablecoin supply across all chains: minting (green) adds '
            'dollars on-chain, redemptions (red) take them off. The 30-day line is the sum of the last 30 bars, '
            'so it moves for two reasons: what happens today and what drops out from 30 days ago. '
            f'The oldest {ROLL} days in the current window (shaded) total {usd_b(roll)}; if the next {ROLL} days '
            f'came in flat, the 30-day figure would move to {usd_b(flat)} on roll-off alone.')
    return fig, subtitle, note


if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building Stablecoin Daily Flows ===')
    data = build()
    fig, subtitle, note = plot(data)
    write_chart(fig, OUTPUT_PATH,
                title='Stablecoin Daily Flows: Mints & Redemptions',
                subtitle=subtitle, note=note,
                source='DeFiLlama · Yahoo Finance',
                default='1Y', min_plot_height=620)
    print(f'Saved: {OUTPUT_PATH}')
    print(subtitle)
    print(note)
