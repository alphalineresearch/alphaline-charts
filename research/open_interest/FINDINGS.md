# BTC positioning signals: what holds up (Dec 2026)

Data: OI in BTC terms (Binance USDT-M + Bybit linear + inverse, 2020-10+), Binance spot & perp daily
taker-buy volume (2020+), aggregate funding from data/funding. Scripts: data.py, analyze.py, analyze2.py,
cvd.py, cvd2.py.

## Open interest
- OI 7d change alone: no edge at 30d. Big 7d OI jumps (>15%) → weaker 90d (−12% median), drops → stronger.
- "Flush" (OI 7d ≤ −10% and price 7d ≤ −5%): 30d median −2%, 90d +7% vs +3.6% base. Weak. With funding
  < 0 too it looked great (+28% 90d) but only 2 episodes.
- OI vs 90d average was the best OI measure 2020–23 (≥15% above → −13.5% 90d, 26% up; ≥15% below →
  +31%, 79% up; month-end rho −0.37 with 90d) but ~0 since 2024 (month-end rho −0.03).
- OI does not forecast volatility either since 2024.
- Glitches: Binance metrics prints 0 on 2022-03-07 and 2024-07-10; filtered.

## Taker flow (CVD)
- Perp 14d taker imbalance (% of volume): month-end Spearman +0.28 vs next 30d (p 0.01, n 83), positive
  every year 2020–2026 (0.17–0.42). z vs 1y > +1σ → +6.5% 30d median, 70% up; < −1σ → −2.6%, 42% up.
  Momentum, not contrarian. Fades/reverses by 90d.
- Spot taker flow: no edge (rho −0.06).
- "Spot-led rally good, perp-led bad": not supported; perp-led rallies did as well or better.
- Charted as docs/btc_perp_taker_flow.html.

## Funding (from earlier work)
- Negative 7d funding worked 2019–23, almost no signals and poor results since 2024.
