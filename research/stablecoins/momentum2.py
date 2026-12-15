exec(open('momentum.py', encoding='utf-8').read().split("for start in ('2020', '2024'):")[0])
for start in ('2020', '2024'):
    sub = pd.Series(d.index >= start, index=d.index)
    rows = [summ(sub, 'all days'),
            summ((acc[30] > 0) & (g[30] < 0) & sub, 'g30<0, g30 accelerating'),
            summ((acc[30] > 0) & (acc[90] > 0) & (g[30] < 0) & sub, 'g30<0, g30 AND g90 accelerating'),
            summ((acc[30] > 0) & (acc[90] <= 0) & (g[30] < 0) & sub, 'g30<0, g30 accel but g90 not'),
            summ((acc[30] > 0) & (acc[90] > 0) & sub, 'both accelerating (any level)'),
            summ((acc[30] < 0) & (acc[90] < 0) & sub, 'both decelerating (any level)')]
    print(f'\n===== from {start}'); print(pd.DataFrame(rows, columns=cols).set_index('cond').to_string())
both = (acc[30] > 0) & (acc[90] > 0) & (g[30] < 0)
st = both & ~both.shift(1, fill_value=False)
ep = pd.DataFrame({'g30': g[30], 'g90': g[90], 'past30': past30 * 100, 'fwd30': fwd[30] * 100, 'fwd60': fwd[60] * 100})[st]
# merge episodes within 21 days
keep = ep.index.to_series().diff().dt.days.fillna(99) > 21
print('\nepisode starts (g30<0, both accelerating; gaps >21d):'); print(ep[keep].round(1).to_string())
print('\nby year, 60d median both-accel vs all:')
for y in range(2020, 2027):
    m = both & (d.index.year == y); a = d.index.year == y
    print(y, int(m.sum()), round(fwd[60][m].median() * 100, 1), round(fwd[60][a].median() * 100, 1))
