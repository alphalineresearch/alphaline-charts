"""Robustness of OI vs 90d average: by period, buckets, non-overlapping monthly test, current reading."""
exec(open('analyze.py', encoding='utf-8').read().split("print('\n=== base")[0])
from scipy import stats
z = feat.oi_vs90
print('latest oi_vs90 %.1f, percentile %.0f' % (z.iloc[-1], (z.dropna() < z.iloc[-1]).mean()*100))
for a, b in (('2020-10', '2022-12'), ('2023-01', '2023-12'), ('2024-01', '2026-12'), ('2020-10', '2026-12')):
    rows = []
    for lo, hi in ((-99, -15), (-15, -5), (-5, 5), (5, 15), (15, 99)):
        m = ((z > lo) & (z <= hi)) & (z.index >= a) & (z.index <= b)
        rows.append(ev(m, f'{lo}..{hi}'))
    print(f'\n--- {a} to {b}')
    table(rows)
# monthly non-overlapping: month-end z vs next 90d (every 3rd month to avoid overlap)
me = pd.DataFrame({'z': z, 'f90': fwd[90], 'f30': fwd[30]}).resample('ME').last().dropna()
for lag, col, step in ((30, 'f30', 1), (90, 'f90', 3)):
    for off in range(step):
        s = me.iloc[off::step]
        r, p = stats.spearmanr(s.z, s[col])
        print(f'month-end z vs {col} (offset {off}, n={len(s)}): rho {r:.2f} p {p:.3f}')
s = me[me.index >= '2024']
print('2024+ month-end z vs f30 rho %.2f p %.3f n %d' % (*stats.spearmanr(s.z, s.f30), len(s)))
# z vs drawdown / vol 2024+
sub = feat.index >= '2024'
for lo, hi in ((-99, -10), (-10, 10), (10, 99)):
    m = (z > lo) & (z <= hi) & sub
    print(f'2024+ z {lo}..{hi}: n {m.sum()}, rv30next {rv_next[m].median()*100:.0f}, dd30 {dd_next[m].median()*100:.1f}, |r30| {fabs[30][m].median()*100:.1f}')
print(z.loc['2026-09-01':].iloc[::7].round(1).to_string())
