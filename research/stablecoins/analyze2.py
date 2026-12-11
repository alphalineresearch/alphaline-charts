"""
research/stablecoins/analyze2.py
Round 2: the leads from round 1, stress-tested.
  A. USDC vs USDT flows: IC by sub-period and horizon, quintiles, ETH as a second asset.
  B. Non-overlapping monthly test (month-end reading → next month's return), so no overlap.
  C. Regime split: does flow mean something different with BTC above / below its 200d MA?
  D. "Flow surprise": the part of 30d flow NOT explained by BTC's past 120 days (rolling
     365d regression) — flows follow price, so the residual is the only place a lead can hide.
  E. Combined USDC + premium-style idea skipped (separate data); here: USDC streaks.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'research/stablecoins')
from analyze import (load, features, fwd, spearman, quintiles, event, episodes, PERIODS,  # noqa: E402
                     DATA_FROM, SIGNAL_FROM)

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)


def ic_by_period(x, d, col='btc', hs=(7, 14, 30, 60, 90)):
    rows = {}
    for lab, a, b in [('all', SIGNAL_FROM, None)] + PERIODS:
        rows[lab] = {f'IC{h}': round(spearman(x[a:b], fwd(d, h, col)[a:b])[0], 3) for h in hs}
    return pd.DataFrame(rows).T


def main():
    d = load()
    d = d[d.index >= DATA_FROM]
    f = features(d)
    uc, ut = d['usdc'], d['usdt']
    for n in (7, 14):
        f[f'usdc_g{n}'] = ((uc / uc.shift(n) - 1) * 100).shift(1)[SIGNAL_FROM:]
        f[f'usdt_g{n}'] = ((ut / ut.shift(n) - 1) * 100).shift(1)[SIGNAL_FROM:]
    # $ flows relative to total supply (so a $1B USDC mint counts the same as $1B USDT)
    t = d['total']
    for c in ('usdc', 'usdt'):
        f[f'{c}_flow30_pct_total'] = ((d[c] - d[c].shift(30)) / t.shift(30) * 100).shift(1)[SIGNAL_FROM:]

    print('\n=== A. USDC vs USDT: IC by period (BTC) ===')
    for c in ('usdc_g7', 'usdc_g14', 'usdc_g30', 'usdc_flow30_pct_total', 'usdt_g7', 'usdt_g30',
              'usdt_flow30_pct_total', 'g30'):
        print(f'\n-- {c}'); print(ic_by_period(f[c], d).to_string())
    print('\n-- usdc_g30 vs ETH'); print(ic_by_period(f['usdc_g30'], d, 'eth').to_string())
    print('\n-- usdt_g30 vs ETH'); print(ic_by_period(f['usdt_g30'], d, 'eth').to_string())
    print('\n-- quintiles usdc_g30, 30d fwd'); print(quintiles(f, d, 'usdc_g30', 30).to_string())
    print('\n-- quintiles usdc_flow30_pct_total, 30d fwd'); print(quintiles(f, d, 'usdc_flow30_pct_total', 30).to_string())

    print('\n=== B. Non-overlapping monthly: month-end reading → next calendar month BTC return ===')
    me = d.resample('ME').last()
    nxt = (me['btc'].shift(-1) / me['btc'] - 1) * 100
    mf = pd.DataFrame({
        'g30': (me['total'] / me['total'].shift(1) - 1) * 100,
        'usdc_g30': (me['usdc'] / me['usdc'].shift(1) - 1) * 100,
        'usdt_g30': (me['usdt'] / me['usdt'].shift(1) - 1) * 100,
        'btc_ret1m': (me['btc'] / me['btc'].shift(1) - 1) * 100,
    })[SIGNAL_FROM:]
    nxt = nxt[SIGNAL_FROM:]
    for c in mf:
        ic, n = spearman(mf[c], nxt)
        tt = ic * np.sqrt(n - 2) / np.sqrt(1 - ic ** 2)
        top = nxt[mf[c] > mf[c].median()].median()
        bot = nxt[mf[c] <= mf[c].median()].median()
        print(f'  {c:10s} IC {ic:+.3f} (t {tt:+.1f}, n {n})  next-month median: above-median {top:+.1f}% vs below {bot:+.1f}%')
    # USDC sign
    for c in ('usdc_g30', 'usdt_g30', 'g30'):
        up, dn = nxt[mf[c] > 0], nxt[mf[c] <= 0]
        print(f'  {c:10s} >0: median {up.median():+.1f}%, up {(up > 0).mean():.0%} (n {len(up)}) | ≤0: median {dn.median():+.1f}%, up {(dn > 0).mean():.0%} (n {len(dn)})')

    print('\n=== C. Regime split: BTC vs its 200d MA ===')
    ma = d['btc'].rolling(200).mean()
    bull = (d['btc'] > ma).shift(1)[SIGNAL_FROM:]
    for h in (30, 90):
        y = (np.exp(fwd(d, h) / 100) - 1) * 100
        y = y[SIGNAL_FROM:]
        tab = {}
        for reg, rm in (('bull (>200d)', bull == True), ('bear (<200d)', bull == False)):  # noqa: E712
            for lab, cm in (('minting (30d > +1%)', f['g30'] > 1), ('flat (0…1%)', (f['g30'] >= 0) & (f['g30'] <= 1)),
                            ('redeeming (30d < 0)', f['g30'] < 0)):
                v = y[(rm & cm).reindex(y.index).fillna(False)].dropna()
                ep = len(episodes((rm & cm).reindex(y.index).fillna(False), 30))
                tab[(reg, lab)] = f'{v.median():+.1f}% / {(v > 0).mean():.0%} / {len(v)}d / {ep}ep' if len(v) else '-'
        print(f'\n  {h}d forward (median / hit / days / episodes):')
        print(pd.Series(tab).unstack().to_string())
        # bear-regime IC of flow features
        for c in ('g30', 'usdc_g30', 'usdt_g30', 'd_g30_30', 'g30_z365'):
            yb = fwd(d, h)[SIGNAL_FROM:]
            for reg, rm in (('bull', bull == True), ('bear', bull == False)):  # noqa: E712
                ic, n = spearman(f[c][rm], yb[rm])
                print(f'    {h}d IC {c:9s} {reg}: {ic:+.3f} (n {n}, t≈{ic*np.sqrt(n/h):+.1f})')

    print('\n=== D. Flow surprise: 30d flow minus what BTC\'s past 120d predicts (rolling 365d OLS) ===')
    g30 = ((t / t.shift(30) - 1) * 100)
    past = pd.DataFrame({f'r{k}': np.log(d['btc'] / d['btc'].shift(k)) for k in (30, 60, 120)})
    res = pd.Series(np.nan, index=d.index)
    for i in range(365 + 120, len(d)):
        win = slice(i - 365, i)
        Y = g30.iloc[win].values
        X = np.c_[np.ones(365), past.iloc[win].values]
        ok = ~np.isnan(Y) & ~np.isnan(X).any(axis=1)
        if ok.sum() < 200:
            continue
        b, *_ = np.linalg.lstsq(X[ok], Y[ok], rcond=None)
        xi = np.r_[1, past.iloc[i].values]
        res.iloc[i] = g30.iloc[i] - xi @ b
    surpr = res.shift(1)[SIGNAL_FROM:]
    print(ic_by_period(surpr, d, hs=(7, 30, 90, 180)).to_string())
    f['surprise'] = surpr
    print(quintiles(f, d, 'surprise', 90).to_string())
    print('current surprise', round(surpr.iloc[-1], 2), 'pctile', round((surpr.dropna() < surpr.iloc[-1]).mean() * 100))

    print('\n=== E. USDC streaks: USDC 30d growth > 0 starting after ≥60d of ≤ 0 ===')
    ug = f['usdc_g30']
    turn = (ug > 0) & ((ug.shift(1) <= 0).rolling(60).sum() == 60)
    r, ev = event(d, 'USDC turns to net minting after 60d+ of redemptions', turn, cooldown=60)
    print(r); print([x.date() for x in ev])
    turn = (f['usdt_g30'] > 0) & ((f['usdt_g30'].shift(1) <= 0).rolling(30).sum() == 30)
    r, ev = event(d, 'USDT turns to net minting after 30d+ of redemptions', turn, cooldown=60)
    print(r); print([x.date() for x in ev])
    print('current usdc_g7/g30', round(f['usdc_g7'].iloc[-1], 2), round(f['usdc_g30'].iloc[-1], 2),
          'usdt_g7/g30', round(f['usdt_g7'].iloc[-1], 2), round(f['usdt_g30'].iloc[-1], 2))


if __name__ == '__main__':
    main()
