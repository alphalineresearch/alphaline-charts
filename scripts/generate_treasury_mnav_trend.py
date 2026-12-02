"""
generate_treasury_mnav_trend.py
Alphaline Research — Treasury Premium Trend: does the direction of MSTR's and BMNR's
premium to their coin holdings say anything about where BTC and ETH go next?

mNAV (net) = market cap ÷ (coins held × coin price + cash − debt − preferred)
  Same definition as the site's Treasury Companies tile and the MSTR mNAV chart. MSTR's
  is blank in late 2022, when debt was close to its whole BTC stack (as on that chart).
  BMNR has no debt or preferred; its "cash" counts everything else it holds: cash &
  marketable securities, its stakes in Beast Industries / Eightco, other moonshots and BTC.

Premium trend: the mNAV (10-day smoothed) against its own average, 100 days for MSTR and
50 days for BMNR (shorter history). Above the average = premium expanding, below = fading.

  1. BTC (log), shaded by MSTR's premium trend
  2. ETH (log), shaded by BMNR's premium trend (BMNR's ETH treasury began July 2025)
  3. mNAV lines for both, with their trend averages

Data sources (no API keys required):
  - Yahoo Finance: MSTR, BMNR, BTC-USD, ETH-USD daily closes (via yfinance)
  - Strategy holdings and share counts: the tables in generate_mstr_pnav_heatmap.py
  - BitMine weekly holdings press releases (8-K exhibit 99.1, SEC EDGAR) and 10-Q/10-K
    share counts: tables below, plus any newer weekly 8-Ks fetched from EDGAR on each run

Writes docs/treasury_mnav_trend.html.

Usage:
    python scripts/generate_treasury_mnav_trend.py
"""

import os
import re
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import yfinance as yf
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alphaline_theme import (apply_theme, write_chart, date_long,             # noqa: E402
                             GOLD, TEXT_3 as MIST, GREEN, RED, ETH_BLUE, WHITE)
from generate_mstr_pnav_heatmap import _build_btc_holdings, _build_shares, _build_capital  # noqa: E402

warnings.filterwarnings('ignore')

# ════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════
OUTPUT_PATH  = os.path.join('docs', 'treasury_mnav_trend.html')
START        = '2020-08-11'          # Strategy's first BTC purchase
SMOOTH_SPAN  = 10                    # days, EWM on mNAV before the trend test
MSTR_TREND   = 100                   # trading days
BMNR_TREND   = 50                    # trading days (shorter history)
SHADE_BASE   = 0.025                 # every week gets this tint (faint near the average)
SHADE_MAX    = 0.24                  # plus up to this much more as the gap widens
SHADE_FULL   = 0.20                  # mNAV 20% above / below its average = full depth
MSTR_COLOR   = GOLD
BMNR_COLOR   = ETH_BLUE
EDGAR_UA     = {'User-Agent': 'chart-builder admin@example.com'}
BMNR_CIK     = 1829311

# ════════════════════════════════════════════
# BITMINE (BMNR) TABLES — from its weekly 8-K press releases on EDGAR
# ════════════════════════════════════════════
# ETH held, as of the date stated in each release
BMNR_ETH_RAW = [
    ('2025-07-14', 163_142), ('2025-07-17', 300_657), ('2025-07-23', 566_776),
    ('2025-07-28', 625_000), ('2025-08-03', 833_137), ('2025-08-10', 1_150_263),
    ('2025-08-17', 1_523_373), ('2025-08-24', 1_713_899), ('2025-08-27', 1_792_690),
    ('2025-08-31', 1_866_974), ('2025-09-07', 2_069_443), ('2025-09-14', 2_151_676),
    ('2025-09-21', 2_416_054), ('2025-09-28', 2_650_900), ('2025-10-05', 2_830_151),
    ('2025-10-12', 3_032_188), ('2025-10-19', 3_236_014), ('2025-10-26', 3_313_069),
    ('2025-11-02', 3_395_422), ('2025-11-09', 3_505_723), ('2025-11-16', 3_559_879),
    ('2025-11-23', 3_629_701), ('2025-11-30', 3_726_499), ('2025-12-07', 3_864_951),
    ('2025-12-14', 3_967_210), ('2025-12-21', 4_066_062), ('2025-12-28', 4_110_525),
    ('2026-01-04', 4_143_502), ('2026-01-11', 4_167_768), ('2026-01-19', 4_203_036),
    ('2026-01-25', 4_243_338), ('2026-02-01', 4_285_125), ('2026-02-08', 4_325_738),
    ('2026-02-16', 4_371_497), ('2026-02-22', 4_422_659), ('2026-03-01', 4_473_587),
    ('2026-03-08', 4_534_563), ('2026-03-15', 4_595_562), ('2026-03-22', 4_660_903),
    ('2026-03-29', 4_732_082), ('2026-04-05', 4_803_334), ('2026-04-12', 4_874_858),
    ('2026-04-19', 4_976_485), ('2026-04-26', 5_078_386), ('2026-05-03', 5_180_131),
    ('2026-05-10', 5_206_790), ('2026-05-17', 5_278_462), ('2026-05-25', 5_390_404),
    ('2026-05-31', 5_416_901), ('2026-06-07', 5_543_872), ('2026-06-14', 5_620_754),
    ('2026-06-21', 5_672_956), ('2026-06-28', 5_700_040), ('2026-07-05', 5_742_237),
    ('2026-07-12', 5_770_038), ('2026-07-19', 5_777_468), ('2026-07-26', 5_787_414),
    ('2026-08-02', 5_797_813), ('2026-08-09', 5_805_238), ('2026-08-16', 5_815_164),
    ('2026-08-23', 5_847_611), ('2026-08-30', 5_901_112), ('2026-09-07', 5_929_198),
    ('2026-09-13', 5_956_378), ('2026-09-20', 5_983_940), ('2026-09-27', 6_001_302),
    ('2026-10-04', 6_016_414), ('2026-10-11', 6_028_946), ('2026-10-18', 6_041_481),
    ('2026-10-25', 6_051_933), ('2026-11-01', 6_060_506), ('2026-11-08', 6_070_092),
    ('2026-11-15', 6_077_745), ('2026-11-22', 6_085_564), ('2026-11-29', 6_093_204),
]
# Everything besides ETH ($M), by release date: cash & marketable securities + equity
# stakes ("moonshots") + BTC (count × BTC price on the release date). Before Aug 25, 2025
# the releases give cash only.
BMNR_OTHER_RAW = [
    ('2025-07-14', 0), ('2025-07-29', 401),
    ('2025-08-25', 583), ('2025-08-28', 797), ('2025-09-02', 656), ('2025-09-08', 288),
    ('2025-09-15', 805), ('2025-09-22', 542), ('2025-09-29', 615), ('2025-10-06', 593),
    ('2025-10-14', 261), ('2025-10-20', 359), ('2025-10-27', 415), ('2025-11-03', 471),
    ('2025-11-10', 479), ('2025-11-24', 855), ('2025-12-01', 935), ('2025-12-08', 1_053),
    ('2025-12-15', 1_055), ('2025-12-22', 1_049), ('2025-12-29', 1_040), ('2026-01-05', 958),
    ('2026-01-12', 1_029), ('2026-01-20', 1_018), ('2026-01-26', 918), ('2026-02-02', 821),
    ('2026-02-09', 828), ('2026-02-17', 900), ('2026-02-23', 920), ('2026-03-02', 1_095),
    ('2026-03-09', 1_427), ('2026-03-16', 1_498), ('2026-03-23', 1_409), ('2026-03-30', 1_276),
    ('2026-04-06', 1_170), ('2026-04-13', 1_019), ('2026-04-20', 1_442), ('2026-04-27', 1_246),
    ('2026-05-04', 999), ('2026-05-11', 1_079), ('2026-05-18', 984), ('2026-05-26', 754),
    ('2026-06-01', 733), ('2026-06-08', 528), ('2026-06-15', 784), ('2026-06-22', 898),
    ('2026-06-29', 821), ('2026-07-06', 791), ('2026-07-13', 744), ('2026-07-20', 637),
    ('2026-07-27', 522), ('2026-08-03', 427), ('2026-08-10', 366), ('2026-08-17', 345),
    ('2026-08-24', 594), ('2026-08-31', 819), ('2026-09-08', 881), ('2026-09-14', 844),
    ('2026-09-21', 1_017), ('2026-09-28', 985), ('2026-10-05', 958), ('2026-10-13', 895),
    ('2026-10-19', 854), ('2026-10-26', 787), ('2026-11-02', 777), ('2026-11-09', 746),
    ('2026-11-16', 709), ('2026-11-23', 681), ('2026-11-30', 673),
]
# Basic shares outstanding: 10-Q / 10-K covers and balance sheets. 2025-07-14 is the
# 4.30M pre-deal count plus the 55.56M PIPE shares that closed July 8, 2025.
BMNR_SHARES_RAW = [
    ('2025-07-14',  59_858_922), ('2025-08-31', 234_712_324), ('2025-11-20', 384_067_823),
    ('2025-11-30', 408_578_823), ('2026-01-12', 454_862_451), ('2026-02-28', 493_905_227),
    ('2026-04-13', 537_628_819), ('2026-05-31', 579_652_432), ('2026-07-09', 603_226_394),
    ('2026-08-31', 613_267_022), ('2026-11-04', 626_451_021),
]

_MON = r'(January|February|March|April|May|June|July|August|September|October|November|December)'


# ════════════════════════════════════════════
# DATA
# ════════════════════════════════════════════
def fetch_close(ticker, start=START):
    raw = yf.download(ticker, start=start, interval='1d', progress=False, auto_adjust=False)
    raw.columns = [(c[0] if isinstance(c, tuple) else c).lower() for c in raw.columns]
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    s = raw['close'].dropna()
    if s.empty:
        raise RuntimeError(f'no prices for {ticker}')
    if ticker.endswith('-USD'):                     # drop today's partial crypto candle
        today = pd.Timestamp.utcnow().normalize().tz_localize(None)
        s = s[s.index < today]
    print(f'  {ticker}: {len(s)} days, latest {s.iloc[-1]:,.2f}')
    return s


def _usd(n, unit):
    return float(n.replace(',', '')) * (1e9 if unit.lower().startswith('b') else 1e6)


def parse_other(t, btc_px):
    """Non-ETH assets in one release, $: cash + stakes + moonshots + BTC."""
    i = t.find('comprised of')
    seg = t[i:i + 700] if i >= 0 else ''
    seg = seg[:seg.find('ETH supply')] if 'ETH supply' in seg else seg[:450]
    c = re.search(r'(?:total cash(?: & marketable securities)?|unencumbered cash) of \$([\d,.]+)\s*'
                  r'(million|MM|billion)', seg, re.I)
    if not c:
        return None
    v = _usd(*c.groups())
    v += sum(_usd(a, u) for a, u in re.findall(r'\$([\d,.]+)\s*(million|billion) stake', seg))
    v += sum(_usd(a, u) for a, u in re.findall(r'moonshots at cost of \$([\d,.]+)\s*(million|billion)', seg))
    b = re.search(r'([\d,]+) Bitcoin', seg)
    if b:
        v += int(b.group(1).replace(',', '')) * btc_px
    return v


def fetch_bmnr_updates(after, btc):
    """Weekly holdings 8-Ks filed after the table ends: ({date: ETH}, {date: other $})."""
    eth, cash = {}, {}
    try:
        sub = requests.get(f'https://data.sec.gov/submissions/CIK{BMNR_CIK:010d}.json',
                           headers=EDGAR_UA, timeout=30).json()['filings']['recent']
        for i, form in enumerate(sub['form']):
            filed = pd.Timestamp(sub['filingDate'][i])
            if form != '8-K' or filed <= after or '7.01' not in sub['items'][i]:
                continue
            acc = sub['accessionNumber'][i].replace('-', '')
            base = f'https://www.sec.gov/Archives/edgar/data/{BMNR_CIK}/{acc}/'
            items = requests.get(base + 'index.json', headers=EDGAR_UA, timeout=30).json()['directory']['item']
            for doc in [x['name'] for x in items if re.search(r'ex-?99', x['name'], re.I)]:
                time.sleep(0.2)
                t = requests.get(base + doc, headers=EDGAR_UA, timeout=30).text
                t = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', t)).replace('&amp;', '&').replace('&rsquo;', "'")
                t = re.sub(r'(\d), (\d{3})', r'\1,\2', t.replace('&nbsp;', ' ').replace('&#160;', ' '))
                m = re.search(r'As of ' + _MON + r' (\d{1,2})(?:st|nd|rd|th)?,? ?(\d{4})?[^.]{0,120}?'
                              r'(?:ETH holdings(?: 1)? total|comprised of) ([\d,]{6,})', t)
                if m:
                    d = pd.Timestamp(f'{m.group(1)} {m.group(2)} {m.group(3) or filed.year}')
                    if d > filed:
                        d = d.replace(year=d.year - 1)
                    eth[d] = int(m.group(4).replace(',', ''))
                o = parse_other(t, float(btc.asof(filed)))
                if o is not None:
                    cash[filed] = o
            time.sleep(0.2)
        if eth:
            print(f'  EDGAR: {len(eth)} newer BMNR updates, latest {max(eth):%Y-%m-%d} {eth[max(eth)]:,} ETH')
    except Exception as e:
        print(f'  EDGAR update failed ({e}); using the tables only')
    return eth, cash


def _daily(raw, idx, how):
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in raw}).sort_index()
    s = s[~s.index.duplicated(keep='last')]
    full = s.reindex(s.index.union(idx))
    full = full.interpolate('time') if how == 'interp' else full.ffill()
    return full.ffill().reindex(idx)


def build_mstr(btc):
    px = fetch_close('MSTR')
    idx = px.index[px.index >= START]
    # holdings, shares and capital structure come from the MSTR mNAV chart's tables
    d = pd.DataFrame({'px': px.reindex(idx), 'coin': btc.reindex(idx, method='ffill')})
    d = d.join(_build_btc_holdings()['btc_held'].rename('coins')).join(_build_shares().rename('shares'))
    d = d.join(_build_capital())
    d[['coins', 'shares', 'debt', 'pref', 'cash']] = d[['coins', 'shares', 'debt', 'pref', 'cash']].ffill()
    d = d.dropna(subset=['px', 'coin', 'coins', 'shares'])
    d[['debt', 'pref', 'cash']] = d[['debt', 'pref', 'cash']].fillna(0)
    btc_val = d['coins'] * d['coin']
    d['nav'] = btc_val + d['cash'] - d['debt'] - d['pref']
    d['mnav'] = (d['px'] * d['shares'] / d['nav']).where(d['nav'] > 0.25 * btc_val)
    return d


def build_bmnr(eth, btc):
    eth_raw, cash_raw = list(BMNR_ETH_RAW), [(d, v * 1e6) for d, v in BMNR_OTHER_RAW]
    new_eth, new_cash = fetch_bmnr_updates(pd.Timestamp(BMNR_ETH_RAW[-1][0]) + pd.Timedelta(days=1), btc)
    eth_raw += [(d, v) for d, v in new_eth.items() if d > pd.Timestamp(BMNR_ETH_RAW[-1][0])]
    cash_raw += [(d, v) for d, v in new_cash.items() if d > pd.Timestamp(BMNR_OTHER_RAW[-1][0])]

    px = fetch_close('BMNR', '2025-07-01')
    idx = px.index[px.index >= BMNR_ETH_RAW[0][0]]
    d = pd.DataFrame({'px': px.reindex(idx), 'coin': eth.reindex(idx, method='ffill'),
                      'coins': _daily(eth_raw, idx, 'step'), 'cash': _daily(cash_raw, idx, 'interp')})

    # Shares: between two reported counts, spread the new shares in proportion to the
    # shares the ETH purchases would have needed (ETH bought × ETH price ÷ BMNR price),
    # since the ETH was bought with at-the-market stock sales. Flat after the last count.
    anchors = pd.Series({pd.Timestamp(a): float(v) for a, v in BMNR_SHARES_RAW})
    need = (d['coins'].diff().clip(lower=0) * d['coin'] / d['px']).fillna(0) + 1.0
    sh = pd.Series(np.nan, index=idx)
    sh[idx <= anchors.index[0]] = anchors.iloc[0]
    for a, b in zip(anchors.index[:-1], anchors.index[1:]):
        seg = need[(need.index > a) & (need.index <= b)]
        if len(seg):
            sh[seg.index] = anchors[a] + seg.cumsum() / seg.sum() * (anchors[b] - anchors[a])
    d['shares'] = sh.ffill()
    d = d.dropna()
    d['nav'] = d['coins'] * d['coin'] + d['cash']
    d['mnav'] = d['px'] * d['shares'] / d['nav']
    return d


def add_trend(d, window):
    d['sm'] = d['mnav'].ewm(span=SMOOTH_SPAN, adjust=False).mean().where(d['mnav'].notna())
    d['avg'] = d['sm'].rolling(window, min_periods=int(window * 0.6)).mean().where(d['sm'].notna())
    d['gap'] = d['sm'] / d['avg'] - 1
    return d


def forward_stats(prem, px, h=180):
    """Median forward return / share positive, premium above vs below its average."""
    p = px.asfreq('D').ffill()
    fwd = (p.shift(-h) / p).reindex(prem.index) - 1
    x = pd.DataFrame({'gap': prem['gap'], 'f': fwd}).dropna()
    x['up'] = x['gap'] >= 0
    up, dn = x[x['up']]['f'], x[~x['up']]['f']
    return dict(up_med=up.median(), up_hit=(up > 0).mean(), dn_med=dn.median(), dn_hit=(dn > 0).mean(),
                n=len(x), first=x.index[0], last=x.index[-1])


def build_dataframe():
    print('Fetching prices...')
    btc = fetch_close('BTC-USD', '2020-01-01')
    eth = fetch_close('ETH-USD', '2020-01-01')
    mstr = add_trend(build_mstr(btc), MSTR_TREND)
    bmnr = add_trend(build_bmnr(eth, btc), BMNR_TREND)
    for n, d in (('MSTR', mstr), ('BMNR', bmnr)):
        r = d.iloc[-1]
        print(f'  {n} {d.index[-1]:%Y-%m-%d}: mNAV {r.mnav:.2f}x (smoothed {r.sm:.2f}x, avg {r.avg:.2f}x, '
              f'{r.gap:+.0%}) · {r.coins:,.0f} coins · {r.shares/1e6:,.1f}M shares')
    return dict(btc=btc[btc.index >= START], eth=eth[eth.index >= START], mstr=mstr, bmnr=bmnr,
                stats=forward_stats(mstr, btc))


# ════════════════════════════════════════════
# CHART
# ════════════════════════════════════════════
def _rgba(h, a):
    h = h.lstrip('#')
    return f'rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a:.3f})'


def shade(fig, d, row):
    """Weekly blocks: green while the premium is above its average, red below; deeper
    the further it sits from the average. Adjacent weeks with the same colour merge."""
    wk = d['gap'].dropna().resample('W-SUN').last().dropna()
    blocks = []
    for end, g in wk.items():
        depth = min(abs(g) / SHADE_FULL, 1.0)
        a = round(SHADE_BASE + SHADE_MAX * depth, 2)
        c = _rgba(GREEN if g >= 0 else RED, a)
        start = end - pd.Timedelta(days=7)
        if blocks and blocks[-1][2] == c:
            blocks[-1][1] = end
        else:
            blocks.append([start, end, c])
    blocks[-1][1] = max(blocks[-1][1], d.index[-1] + pd.Timedelta(days=1))
    for x0, x1, c in blocks:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c, line_width=0, layer='below', row=row, col=1)


def plot_treasury_mnav_trend(D):
    mstr, bmnr, st = D['mstr'], D['bmnr'], D['stats']
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[0.36, 0.28, 0.36])

    shade(fig, mstr, 1)
    shade(fig, bmnr, 2)

    fig.add_trace(go.Scatter(x=D['btc'].index, y=D['btc'], name='BTC Price', mode='lines',
                             line=dict(color=WHITE, width=1.5),
                             hovertemplate='%{x|%Y-%m-%d}<br>BTC: $%{y:,.0f}<extra></extra>'), row=1, col=1)
    fig.add_trace(go.Scatter(x=D['eth'].index, y=D['eth'], name='ETH Price', mode='lines',
                             line=dict(color=WHITE, width=1.5), showlegend=False,
                             hovertemplate='%{x|%Y-%m-%d}<br>ETH: $%{y:,.0f}<extra></extra>'), row=2, col=1)

    for name, d, color, win in (('MSTR', mstr, MSTR_COLOR, MSTR_TREND), ('BMNR', bmnr, BMNR_COLOR, BMNR_TREND)):
        cd = np.stack([d['mnav'], d['gap'] * 100], axis=-1)
        fig.add_trace(go.Scatter(x=d.index, y=d['sm'], name=f'{name} mNAV', mode='lines',
                                 line=dict(color=color, width=2), customdata=cd,
                                 hovertemplate=('%{x|%Y-%m-%d}<br>' + name + ' mNAV: %{customdata[0]:.2f}x'
                                                '<br>Smoothed: %{y:.2f}x<br>vs ' + str(win) +
                                                '-day avg: %{customdata[1]:+.0f}%<extra></extra>')), row=3, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d['avg'], name=f'{name} {win}-day avg', mode='lines',
                                 line=dict(color=_rgba(color, 0.75), width=1.1, dash='dot'),
                                 hovertemplate='%{x|%Y-%m-%d}<br>' + name + f' {win}-day avg: ' +
                                               '%{y:.2f}x<extra></extra>'), row=3, col=1)

    x0, x1 = D['btc'].index[0], D['btc'].index[-1] + pd.Timedelta(days=30)
    fig.add_shape(type='line', x0=x0, x1=x1, y0=1, y1=1, line=dict(color=MIST, width=0.8, dash='dash'),
                  row=3, col=1)

    apply_theme(fig)
    fig.update_yaxes(type='log', tickformat='$,.0f', title_text='BTC (log)', row=1, col=1)
    fig.update_yaxes(type='log', tickformat='$,.0f', title_text='ETH (log)', row=2, col=1)
    top = max(mstr['sm'].max(), bmnr['sm'].max())
    fig.update_yaxes(type='log', title_text='mNAV (log)', row=3, col=1,
                     tickvals=[0.5, 0.7, 1, 1.5, 2, 3, 4, 5], ticktext=['0.5×', '0.7×', '1×', '1.5×', '2×', '3×', '4×', '5×'],
                     range=[np.log10(0.5), np.log10(top * 1.1)])
    fig.update_xaxes(range=[x0, x1])

    m, b = mstr.iloc[-1], bmnr.iloc[-1]
    word = lambda g: 'above' if g >= 0 else 'below'
    subtitle = (f'<b>MSTR mNAV {m.mnav:.2f}×</b>, {abs(m.gap):.0%} {word(m.gap)} its {MSTR_TREND}-day avg  ·  '
                f'<b>BMNR {b.mnav:.2f}×</b>, {abs(b.gap):.0%} {word(b.gap)} its {BMNR_TREND}-day avg  ·  '
                f'{date_long(mstr.index[-1])}')
    return fig, subtitle


# ════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs('docs', exist_ok=True)
    print('=== Building Treasury Premium Trend ===')
    D = build_dataframe()
    fig, subtitle = plot_treasury_mnav_trend(D)
    st = D['stats']
    write_chart(fig, OUTPUT_PATH,
                title='Treasury Premium Trend',
                subtitle=subtitle,
                note=('mNAV (net): market cap ÷ (coins held × price + cash − debt − preferred), as on the MSTR mNAV chart. Lines are '
                      f'{SMOOTH_SPAN}-day smoothed; dotted lines are each premium\'s own average '
                      f'({MSTR_TREND} days MSTR, {BMNR_TREND} days BMNR). Shading: green while the premium is above '
                      'its average (expanding), red below (fading); deeper the further from the average. '
                      f'Since {st["first"]:%b %Y}, with MSTR\'s premium above its average BTC\'s median 180-day return was '
                      f'{st["up_med"]:+.0%} ({st["up_hit"]:.0%} of days positive), vs {st["dn_med"]:+.0%} '
                      f'({st["dn_hit"]:.0%}) below it. Overlapping windows, few full cycles; BMNR has under '
                      'a year and a half of history.'),
                source='Yahoo Finance · Strategy & BitMine 8-Ks, 10-Qs (SEC EDGAR)',
                default='All', min_plot_height=560)
    print(f'Saved: {OUTPUT_PATH}')
