"""T1-B retrospective summary: RMSLE under observed weather, the 28-day proxy and the ex-ante scenario X."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; O = HERE / 'outputs'; sys.path.insert(0, str(HERE.parent / 'T1A_unseen'))
import summarize_t1a as st
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400)
s = pd.concat([pd.read_csv(p) for p in sorted(O.glob('exante_retro_stream_*.csv'))], ignore_index=True)
ORDER = [m for m in ['L', 'H', 'S', 'L+S', 'W', 'E3w', 'C', 'T', 'E3', 'E4', 'L4', 'H4', 'HA14'] if m in set(s.model)]
lines = []
def show(t, f):
    lines.append(f'=== {t} ===\n{f.to_string()}\n')
r = s.groupby(['dataset', 'scenario', 'model', 'origin'])[['n', 'sse']].sum(); r = np.sqrt(r.sse / r.n)
four = r.groupby(['dataset', 'scenario', 'model']).mean().unstack('model').reindex(columns=ORDER)
show('RMSLE, equal-origin mean (blank = needs the GPU run under scenario X)', four.round(4)); four.to_csv(O / 'exante_retro_rmsle.csv')
show('RMSLE by origin, LightGBM (L), L+S and TOWT (W)', r[r.index.get_level_values('model').isin(['L', 'L+S', 'W'])].unstack('scenario')[['observed', 'exante', 'proxy']].round(4))
rel = four.copy()
for ds in rel.index.get_level_values(0).unique():
    rel.loc[ds] = (100 * (four.loc[ds] / four.loc[(ds, 'observed')] - 1)).to_numpy()
show('Change of RMSLE relative to observed weather, %', rel.round(1))
b = s.groupby(['dataset', 'scenario', 'model', 'origin', 'band'])[['n', 'sse']].sum(); b = np.sqrt(b.sse / b.n).groupby(['dataset', 'scenario', 'model', 'band']).mean().unstack('band')[['d1_7', 'd8_28', 'd29_62']]
show('Horizon bands (equal-origin mean), L and L+S', b[b.index.get_level_values('model').isin(['L', 'L+S', 'W'])].round(4))
# paired contrasts under each weather setting (foundation-free part now; the full family after the GPU run)
g = s.groupby(['dataset', 'scenario', 'origin', 'model', 'building_id', 'meter', 'site_id'], as_index=False)[['n', 'sse']].sum().rename(columns={'model': 'method'})
rows = []
for ds, cl in [('bdg2017', 'site_id'), ('cofactor2021', 'building_id')]:
    for scen in ['observed', 'proxy', 'exante']:
        gg = g[(g.dataset == ds) & (g.scenario == scen)]; have = set(gg.method); origins = sorted(gg.origin.unique())
        fam = [c for c in [('L+S', 'L'), ('E3', 'L'), ('E4', 'L'), ('L4', 'L'), ('HA14', 'L'), ('W', 'L'), ('E3w', 'L')] if c[0] in have]
        for cand, ctrl in fam:
            rows.append(dict(dataset=ds, weather=scen, **st.paired(gg, cl, cand, ctrl, origins, family=len(fam))))
iv = pd.DataFrame(rows); iv.to_csv(O / 'exante_retro_contrasts.csv', index=False)
show('Paired contrasts vs LightGBM, four-origin (gain %, Bonferroni within setting; sign-flip p)', iv.set_index(['dataset', 'weather', 'contrast'])[['gain_pct', 'lo', 'hi', 'signflip_p']].round(3))
(O / 'exante_retro_summary.txt').write_text('\n'.join(lines), encoding='utf8'); print('\n'.join(lines))
