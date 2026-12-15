# Stablecoin supply as a BTC lead — findings (Dec 8, 2026)

Scripts: `data.py` (DeFiLlama + Yahoo, cached), `analyze.py` (round 1: ~20 features, IC, partial IC,
lead/lag, quintiles, event studies vs random dates), `analyze2.py` (round 2: USDC vs USDT, monthly
non-overlapping, bull/bear split, flow surprise). Run from the repo root.

Sample: signals Jan 2020 – Dec 2026. DeFiLlama misses most supply before mid-2019 (USDT on Omni
etc. not tracked), so 2018–19 growth rates are artefacts. Features use data to the prior day.

## Headline
Total stablecoin supply mostly **follows** BTC: 30d growth correlates +0.26…+0.33 with BTC's past
15–120 days, +0.15 with the next 30, ~0 beyond 45. Raw growth, SSR, drawdown from supply ATH,
divergence and every event study failed to beat random dates (p > 0.1), and signs flip by period.

## What has some lead
1. **USDC 30d growth → next 30d BTC.** Best single feature. IC +0.185 (daily); monthly,
   non-overlapping (83 months): IC +0.255, t +2.4. USDC net minting month → next month BTC median
   +6.4% (61% up, n 51) vs −3.6% (42%, n 33). Positive in all three periods at 30d (0.22 / 0.19 /
   0.08) but fading in 2024–26, and gone at 60–90d recently. USDT shows no such lead.
   Fits the Coinbase-premium result: US / institutional dollars move first.
2. **Flows matter in bear markets, not bull markets** (BTC < 200d MA). 30d forward:
   minting > +1% → +6.3%, 67% up (21 episodes); flat 0–1% → −7.7%, 40% (13); redeeming → +0.8%.
   Change in 30d flow over 30d (acceleration) in bears: IC +0.36, t ≈ 2.1. In bulls, ~0.
3. **Flow surprise** (30d growth minus what BTC's past 30/60/120d predicts, rolling 365d OLS):
   IC90 +0.145, IC180 +0.171, positive in all three periods at 180d (0.19 / 0.27 / 0.17).
   Most consistent sign, modest size.

Anecdotal (n ≤ 5): USDC turning to net minting after 60d+ of redemptions (Nov 2022, Sep 2023,
Dec 2023, Aug 2026): 90d median +51%, p 0.07. USDT turning after 30d+: 30d median +22%, p 0.08.

## Caveats
~25 features × 4 horizons × 3 periods tested: a t of 2–2.5 is borderline after that much searching.
Two cycles of data. Treat 1–2 as conditions to watch, not a trading rule.

## Dec 8, 2026 reading
BTC below 200d MA (bear regime). 30d flow −4.0% (3rd pct), but improving: 14d change +1.9 pts
(83rd pct). USDC 30d −2.6%, USDT −2.8%, both still redeeming; 7d both negative. Surprise +0.5
(neutral). None of the lead conditions has fired yet; the trigger to watch is USDC 30d turning
positive while BTC is still below its 200d.

## Long horizon (1y / 2y) — `analyze3.py`
Effective sample at 1y is ~6 independent years (2020–26), and really one full cycle: read as case
studies. Over a year the relationship is **contrarian**: supply is a late-cycle gauge.

- Supply 1y growth: IC365 −0.50, IC730 −0.78; same sign in 2020–22 (−0.29) and 2023–25 (−0.88).
- Month-ends with 1y supply growth < 0 (Nov 22 – Jan 24): BTC 1y later median +127%, 15/15 up.
  Supply > 10% below ATH (May 22 – Oct 23): +103%, 26/27 up. Supply within 1% of ATH (mostly
  2020–21, 2025): −23%, 29% up. 1y growth > 50%: −27%.
- Why: supply peaks and bottoms *after* BTC. 2022: BTC peak Nov 21 → supply peak Apr 22 (+5 mo);
  BTC bottom Nov 21 2022 → supply bottom Oct 14 2023 (+327 days). This cycle: BTC peak Oct 6 2025 →
  supply peak May 17 2026 (+7 mo). By the time supply is shrinking y/y, BTC has historically been
  at or near its low; supply only confirms the recovery months later (y/y turned positive Feb 2024
  at $45k → +113% in a year).
- SSR (BTC mcap ÷ stablecoin supply) runs against the "dry powder" story: SSR z < −1.5 → BTC 1y
  median −22% (38% up); SSR z > +1.5 → +107% (91% up). Low SSR has meant mid-bear, not a bottom.
- Confounds: one bear (2022) carries the contrarian result, and part of its contraction was
  structural (UST collapse, BUSD wind-down); the halving cycle lines up with the same dates.

Dec 8, 2026: 1y supply growth −7.8% (turned negative in Oct 2026, first time since Jan 2024);
supply 10.6% below ATH (just crossed −10%); SSR z −2.8 (2nd pct). The supply-contraction readings
match the 2022–23 bottoming window; SSR matches the 2022 mid-bear. n = 1 precedent.

## Flow window length (14d … 365d, % of supply) — `windows.py`
The sign **flips between halves at every window**: 2020–22 rank IC is positive everywhere (minting →
better BTC; strongest 90–180d window → 90–180d ahead, +0.33…+0.38); 2023–26 it is negative
everywhere (minting → worse; strongest at long windows, 365d flow → 180d ahead −0.57). Full sample
nets to ~0. No window is stable. Likely reading (a hypothesis): in 2020–21 stablecoin growth *was*
the bull's fuel; since the ETFs, BTC demand comes through other pipes and stablecoin growth runs
late (it kept growing into the 2025 top and seven months past it).
Bear-only: short windows lean positive at 30d (+0.20 for the 30d flow); long windows lean
contrarian at 180d (−0.23…−0.40). Deepest-outflow tables are 2022–23 dominated (1y: +121%).
Dec 8, 2026: short windows near records (30d −4.0%, 3rd pct; 60d −8.3%, 2nd pct) but long windows
are moderate (180d −8.5%, 14th; 365d −7.8%, 15th) vs 2022–23 records of −22% (180d) and −31% (365d).

## Does the 180d flow turning up mark the end of a bear? — `turn_180d.py`, `early_cycle.py`
2022: 180d flow troughed Oct 28, 2022 at −22.3%, 24 days before BTC's low (Nov 21, $15.8k).
Turn rules (180d flow, all known on the day):
  - off its 1y low by 3–5 pts while negative: Nov 5–7, 2022 ($20.6–21.3k; FTX then took BTC −23%
    lower) → +65–72% in a year.
  - 30d change in the 180d flow positive for 30 straight days while below −5%: Dec 4, 2022
    ($17.1k, 13 days after the low) → +145% in a year.
  - back above zero: Dec 3, 2023 ($40k, +377 days) → +140%. Late but still early in the bull.
No false starts 2020–26 — but they had only one bear to fire in (n = 1).
2018 (CoinMetrics; counts Tether treasury tokens, so understates the late-2018 redemptions): 180d
flow bottomed Jan 3, 2019 at −1.8%, 19 days after BTC's low ($3.2k); back above zero Jan 4, 2019
($3.9k) → +92% in a year. Same order of events, too shallow for the turn rules to fire.
2025–26 so far: 180d trough Nov 22, 2026 at −9.5%, 13 days before BTC's low to date ($43.0k,
Dec 5); now −8.2%. No rule has fired: needs ≥ −6.5% (3-pt rule) or 30 straight days of improvement
while below −5% (earliest ~late Dec / early Jan).

## The 2022–23 USDT spike was a rotation, not new money
Nov 2022 (FTX): USDT 30d went from +$1.3B to −$4.0B; total was negative all month (−1.2…−3.2%
of supply). BUSD grew on Binance's auto-conversion of USDC. No net inflow.
The big teal spike is Mar 2023 (SVB / USDC depeg, Paxos ordered to stop BUSD): USDT 30d +$9.0B
(+6.7% of supply) while USDC −$7.9B and BUSD −$3.6B; total −$1.3B. Money switched coins.
The real "money coming back" signal in that cycle was the slower one: total 180d flow improving
from Nov 2022, and USDT minting ~+1% a month from Jan 2023 while the total was still negative.

## Momentum turns in supply growth (Dec 2026) — momentum.py, momentum2.py
- State "outflows slowing" = 30d supply growth < 0 but higher than 14 days ago.
  2020+: BTC next 60d median +12.1% (64% up) vs +1.6% (53%) when outflows are accelerating; 30d edge ~nil.
  2024+: next 30d +8.9% (72% up), 60d +24.2% (86% up), only 8 episodes. BTC's past 30d ≈ 0 in this
  state, so it is not just chasing a bounce.
- Fits Feb–Mar 2026 (→ April bounce) and Aug 2026 (→ Sep/Oct bounce). Failed in Apr/Jun 2022 and Jan 2026
  (BTC −25% to −35% after).
- Requiring 90d growth to turn too did not filter the failures.
- Monthly non-overlapping: 2-week change in 90d growth vs next 30d rho +0.20 (p 0.07), same after
  controlling BTC momentum. Modest, similar to perp taker flow.
- Dec 11 2026: 30d growth −2.6%, up from −6.2% (Nov 21) → in the "outflows slowing" state since late Nov.
  60d/90d growth still at their lows (Dec 6). Part of the 30d improvement is the heavy Nov 10–21 redemption
  days rolling out of the window, but the last 7 days were net minting (+$2.0B).
