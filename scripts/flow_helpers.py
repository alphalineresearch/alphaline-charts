"""
flow_helpers.py
Shared pieces for the positioning / flow charts:
  generate_btc_funding_rate.py · generate_btc_coinbase_premium.py · generate_stablecoin_supply.py

  - get_json(): requests with retries and a browser User-Agent
  - fetch_price(): Yahoo daily closes
  - regime_runs() + shade_runs(): contiguous regime blocks drawn as a few vrects
    (one per run, not one per day)
  - forward_stats(): what BTC did over the next N days after a condition held
"""

import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/130.0 Safari/537.36')


def get_json(url, params=None, tries=3, method='GET', body=None, timeout=60):
    for i in range(tries):
        try:
            if method == 'POST':
                r = requests.post(url, json=body, headers={'User-Agent': UA}, timeout=timeout)
            else:
                r = requests.get(url, params=params, headers={'User-Agent': UA}, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def get_bytes(url, tries=3, timeout=60):
    for i in range(tries):
        try:
            r = requests.get(url, headers={'User-Agent': UA}, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def fetch_price(ticker='BTC-USD', start='2018-01-01'):
    px = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    return px['Close'].dropna().rename('close')


def hex_to_rgba(h, a=0.35):
    h = h.lstrip('#')
    return f'rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})'


def regime_runs(labels):
    """labels: daily Series of regime keys (None/NaN = no shading).
    Returns [(start, end_exclusive, key)] for each unbroken run."""
    s = labels.dropna()
    s = s[s.astype(str) != 'None']
    if s.empty:
        return []
    out, start, prev_d, prev_k = [], s.index[0], s.index[0], s.iloc[0]
    for d, k in s.iloc[1:].items():
        if k != prev_k or (d - prev_d).days > 1:
            out.append((start, prev_d + pd.Timedelta(days=1), prev_k))
            start = d
        prev_d, prev_k = d, k
    out.append((start, prev_d + pd.Timedelta(days=1), prev_k))
    return out


def shade_runs(fig, labels, colors, row=1, col=1):
    """colors: {key: rgba}. One vrect per run."""
    for x0, x1, k in regime_runs(labels):
        c = colors.get(k)
        if c:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=c, line_width=0, layer='below', row=row, col=col)


def forward_stats(close, mask, horizon=30):
    """BTC's forward `horizon`-day return on days where mask is True, against all days.
    Episodes = separate runs of the condition (days overlap, so count both)."""
    close = close.dropna()
    fwd = close.shift(-horizon) / close - 1
    mask = mask.reindex(close.index).fillna(False).astype(bool)
    valid = fwd.notna()
    sel, base = fwd[mask & valid], fwd[valid]
    runs = int((mask & ~mask.shift(1, fill_value=False)).sum())
    if len(sel) == 0:
        return None
    return dict(n_days=len(sel), episodes=runs,
                median=sel.median() * 100, hit=(sel > 0).mean() * 100,
                base_median=base.median() * 100, base_hit=(base > 0).mean() * 100)


def pct(v, d=1):
    return f'({abs(v):.{d}f}%)' if v < 0 else f'+{v:.{d}f}%'


def usd_b(v, d=1):
    return f'(${abs(v):,.{d}f}B)' if v < 0 else f'+${v:,.{d}f}B'


def stats_line(st, label, horizon=30):
    if not st:
        return ''
    return (f'{label}: BTC next {horizon}d median {pct(st["median"])}, up {st["hit"]:.0f}% of the time '
            f'({st["n_days"]:,} days, {st["episodes"]} episodes) vs. {pct(st["base_median"])} / '
            f'{st["base_hit"]:.0f}% on all days.')


def ordinal(n):
    n = int(round(n))
    suf = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f'{n}{suf}'


def stats_compact(horizon, items):
    """One line: 'BTC next 30d — funding < 0: median +9.4%, up 73% (28 episodes) · ... · all days +1.7%, up 54%.'
    items: [(label, forward_stats result)]."""
    items = [(lab, st) for lab, st in items if st]
    if not items:
        return ''
    body = ' · '.join(f'{lab}: median {pct(st["median"])}, up {st["hit"]:.0f}% ({st["episodes"]} episodes)'
                      for lab, st in items)
    b = items[0][1]
    return f'BTC next {horizon}d — {body} · all days {pct(b["base_median"])}, up {b["base_hit"]:.0f}%.'
