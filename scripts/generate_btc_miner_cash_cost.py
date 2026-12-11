"""
generate_btc_miner_cash_cost.py
Alphaline Research: BTC price vs. miner cash cost (electricity only) and all-in cost

The cash cost is the power bill to mine one BTC at the fleet's average efficiency.
It is the line where machines actually switch off: below it a rig loses money on
every hash, so it is unplugged. The all-in cost adds everything else a miner pays
(hosting, staff, SG&A, and depreciation of the rigs). Between the two lines miners
keep hashing but are not earning back their capital: the squeeze zone.

Cost model (same assumptions as generate_btc_production_cost_charts.py):
  fleet efficiency by era (_HIST_EFF), $0.05/kWh, PUE 1.10, 30-day average.
Differences: BTC earned per day includes transaction fees (blockchain.info), since
fees are part of what keeps a rig switched on; all-in = cash cost x ALL_IN_MULT.

Writes docs/btc_miner_cash_cost.html

Usage:
    python scripts/generate_btc_miner_cash_cost.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from alphaline_theme import (apply_theme, write_chart, date_long, GOLD, WHITE, GREEN, RED,
                             RED_DEEP, TEXT_2, TEXT_3)
from generate_btc_production_cost_charts import (
    fetch_blockchain_chart, fetch_hash_rate_history, fetch_btc_price, hex_to_rgba,
    _hist_eff, _hist_sub, electricity_cost_kwh, PUE, _HIST_HALVINGS,
)

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# ════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════
# Non-power costs + depreciation on top of the power bill. Listed miners report
# power at roughly 55% of their all-in cost per BTC once rig depreciation is
# counted, so all-in ~ 1.8x the electricity-only cost.
ALL_IN_MULT = 1.8
SMOOTH_DAYS = 30
START       = '2014-01-01'

OUTPUT = os.path.join('docs', 'btc_miner_cash_cost.html')
SOURCE = 'blockchain.info · Mempool.space · Yahoo Finance · Alphaline cost model'

PURPLE = '#9B72CF'


# ════════════════════════════════════════════
# DATA
# ════════════════════════════════════════════
def fetch_fees_btc():
    """Transaction fees paid to miners, BTC per day."""
    print('Fetching transaction fees (blockchain.info)...')
    try:
        fees = fetch_blockchain_chart('transaction-fees')['value']
        fees.index = pd.to_datetime(fees.index).tz_localize(None)
        print(f'  {len(fees)} rows | latest {fees.iloc[-1]:,.1f} BTC/day')
        return fees
    except Exception as e:  # noqa: BLE001
        print(f'  fees unavailable ({e}); subsidy only')
        return None


def build_costs(historical_hr, fees):
    hc = historical_hr.loc[START:].copy()
    hc['eff_jth']   = hc.index.map(_hist_eff)
    hc['subsidy']   = hc.index.map(_hist_sub)
    daily_kwh       = hc['hashrate_eh'] * 1e6 * hc['eff_jth'] * PUE * 86400 / 3.6e6
    power_usd       = daily_kwh * electricity_cost_kwh
    btc_day         = 144 * hc['subsidy']
    if fees is not None:
        # blockchain.info fees run a few days behind the hash rate: carry the last
        # 30-day average forward rather than dropping to zero
        f = fees.reindex(hc.index)
        f = f.fillna(fees.rolling(30).mean().reindex(hc.index, method='ffill'))
        btc_day = btc_day + f.fillna(0)
    cash = (power_usd.rolling(SMOOTH_DAYS).sum() / btc_day.rolling(SMOOTH_DAYS).sum()).dropna()
    allin = cash * ALL_IN_MULT
    print(f'Cash cost: latest ${cash.iloc[-1]:,.0f} | all-in ${allin.iloc[-1]:,.0f}')
    return cash.rename('cash'), allin.rename('allin')


def runs(mask):
    """(start, end) date pairs for each run of True in a boolean series."""
    out, start, prev = [], None, None
    for d, v in mask.items():
        if v and start is None:
            start = d
        if not v and start is not None:
            out.append((start, prev))
            start = None
        prev = d
    if start is not None:
        out.append((start, prev))
    return out


# ════════════════════════════════════════════
# CHART
# ════════════════════════════════════════════
def plot(df):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.68, 0.32], vertical_spacing=0.04)

    # Days the price sat under the cash cost: rigs switching off
    for x0, x1 in runs(df['btc'] < df['cash']):
        for r in (1, 2):
            fig.add_vrect(x0=x0, x1=x1 + pd.Timedelta(days=1), fillcolor=hex_to_rgba(RED_DEEP, 0.18),
                          line_width=0, layer='below', row=r, col=1)

    # Panel 1: squeeze zone between the two costs
    fig.add_trace(go.Scatter(
        x=df.index, y=df['cash'], mode='lines', name='Cash cost (electricity only)',
        line=dict(color=RED, width=1.8),
        hovertemplate='%{x|%Y-%m-%d}<br>Cash cost: $%{y:,.0f}<extra></extra>'), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['allin'], mode='lines', name=f'All-in cost ({ALL_IN_MULT:.1f}× cash)',
        line=dict(color=GREEN, width=1.8),
        fill='tonexty', fillcolor=hex_to_rgba(GOLD, 0.10),
        hovertemplate='%{x|%Y-%m-%d}<br>All-in cost: $%{y:,.0f}<extra></extra>'), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['btc'], mode='lines', name='BTC Price',
        line=dict(color=GOLD, width=2.0),
        hovertemplate='%{x|%Y-%m-%d}<br>BTC: $%{y:,.0f}<extra></extra>'), row=1, col=1)

    # Legend keys for the shading
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name='Squeeze zone (above cash, below all-in)',
                             marker=dict(symbol='square', size=10, color=hex_to_rgba(GOLD, 0.35))), row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name='Price below cash cost (rigs switch off)',
                             marker=dict(symbol='square', size=10, color=hex_to_rgba(RED_DEEP, 0.45))), row=1, col=1)

    # Panel 2: price as a multiple of the cash cost
    x_ends = [df.index[0], df.index[-1] + pd.Timedelta(days=120)]
    for lvl, col, lbl in [(1.0, RED, 'Switch-off (1.0×)'), (ALL_IN_MULT, GREEN, f'All-in ({ALL_IN_MULT:.1f}×)')]:
        fig.add_trace(go.Scatter(
            x=x_ends, y=[lvl, lvl], mode='lines', name=lbl, showlegend=False,
            line=dict(color=col, width=1.0, dash='dot'), hoverinfo='skip'), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['mult'], mode='lines', name='Price ÷ cash cost',
        line=dict(color=WHITE, width=1.4),
        hovertemplate='%{x|%Y-%m-%d}<br>Price ÷ cash cost: %{y:.2f}×<extra></extra>'), row=2, col=1)

    # Halvings
    for d, _ in _HIST_HALVINGS:
        if pd.Timestamp(d) >= df.index[0]:
            for r in (1, 2):
                fig.add_vline(x=pd.Timestamp(d).timestamp() * 1000, line_color=hex_to_rgba(PURPLE, 0.45),
                              line_width=0.8, line_dash='dash', row=r, col=1)

    fig.add_annotation(xref='x domain', x=0.005, yref='y2 domain', y=0.98, xanchor='left', yanchor='top',
                       showarrow=False, font=dict(color=TEXT_2),
                       text=(f'<span style="color:{RED}">1.0× = switch-off</span> · '
                             f'<span style="color:{GREEN}">{ALL_IN_MULT:.1f}× = all-in breakeven</span>'))

    apply_theme(fig)
    fig.update_yaxes(title_text='$/BTC  (log)', type='log', zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text='Price ÷ cash cost  (log)', type='log', zeroline=False, row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    return fig


# ════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building BTC Miner Cash Cost vs All-in Cost ===\n')

    historical_hr = fetch_hash_rate_history()
    fees          = fetch_fees_btc()
    btc_px        = fetch_btc_price()
    cash, allin   = build_costs(historical_hr, fees)

    df = pd.DataFrame({'btc': btc_px})
    df['cash']  = cash.reindex(df.index, method='ffill')
    df['allin'] = allin.reindex(df.index, method='ffill')
    df = df.loc[START:].dropna()
    df['mult'] = df['btc'] / df['cash']

    last = df.iloc[-1]
    below = df['btc'] < df['cash']
    last_below = df.index[below][-1] if below.any() else None
    zone = ('below cash cost: rigs switching off' if last['btc'] < last['cash']
            else 'squeeze zone: above cash, below all-in' if last['btc'] < last['allin']
            else 'above all-in cost')
    print(f'BTC ${last["btc"]:,.0f} | cash ${last["cash"]:,.0f} | all-in ${last["allin"]:,.0f} | {zone}')

    fig = plot(df)
    write_chart(
        fig, OUTPUT,
        title='BTC Miner Cash Cost vs. All-in Cost',
        subtitle=(f'<b>BTC ${last["btc"]:,.0f}</b> · cash cost ${last["cash"]:,.0f} · '
                  f'all-in ${last["allin"]:,.0f} · {last["mult"]:.2f}× cash cost · {zone} · '
                  f'{date_long(df.index[-1])}'),
        note=(f'Cash cost = electricity only (fleet-average J/TH, $0.05/kWh, PUE 1.1, fees included): '
              f'where rigs switch off. All-in = {ALL_IN_MULT:.1f}× cash, adding opex and rig depreciation'
              + (f' · price last under cash cost {date_long(last_below)}' if last_below is not None else '')),
        source=SOURCE, default='5Y', end=df.index[-1], min_plot_height=420)
    print(f'Saved: {OUTPUT}')
