"""Tables from score_retro_all.py (BDG2 2017 and COFACTOR 2021, three weather settings; retrospective / post hoc).

Outputs in outputs/:
  retro_all_rmsle.csv            RMSLE by data set, setting, model: January, four-origin mean, three horizon bands
  retro_all_ab_family.csv        the five contrasts of experiments A/B (E3, E4, H4, L4 vs L; H4 vs L4), both end
                                 points, each setting, Bonferroni over five; the observed and proxy rows must equal
                                 outputs/A_B_paired_intervals.csv of the revision folder (checked here)
  exante_retro_ab_family.csv     the ex-ante rows of that table (read by the manuscript table script)
  retro_all_family9.csv          the nine contrasts of the sealed prospective protocol, four-origin, each setting
  retro_all_energy.csv           energy read-outs by group, setting and model (mean of four origins)
  retro_all_summary.txt
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; O = HERE / 'outputs'; sys.path.insert(0, str(HERE.parent / 'T1A_unseen'))
import summarize_t1a as st
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 600)
files = sorted(O.glob('retro_all_stream_*.csv'))
s = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
ORDER = [m for m in ['L', 'H', 'S', 'L+S', 'C', 'T', 'E3', 'E4', 'L4', 'H4', 'HA14', 'W', 'E3w', 'E4n', 'E5n', 'E4g', 'E5g'] if m in set(s.model)]
SCEN = ['observed', 'exante', 'proxy']; lines = []


def show(title, frame):
    lines.append(f'=== {title} ===\n{frame.to_string()}\n')


# ---- RMSLE ----
o = s.groupby(['dataset', 'scenario', 'model', 'origin'], as_index=False)[['n', 'sse']].sum(); o['rmsle'] = np.sqrt(o.sse / o.n)
four = o.groupby(['dataset', 'scenario', 'model']).rmsle.mean().rename('four_origin')
jan = o[o.origin.str.endswith('-01-01')].groupby(['dataset', 'scenario', 'model']).rmsle.mean().rename('January')
b = s.groupby(['dataset', 'scenario', 'model', 'origin', 'band'], as_index=False)[['n', 'sse']].sum(); b['rmsle'] = np.sqrt(b.sse / b.n)
bands = b.groupby(['dataset', 'scenario', 'model', 'band']).rmsle.mean().unstack('band')[['d1_7', 'd8_28', 'd29_62']]
rm = pd.concat([jan, four, bands], axis=1); rm.to_csv(O / 'retro_all_rmsle.csv')
show('RMSLE, four-origin mean', four.unstack('model').reindex(columns=ORDER).reindex(SCEN, level='scenario').round(4))
show('RMSLE, January origin', jan.unstack('model').reindex(columns=ORDER).reindex(SCEN, level='scenario').round(4))
show('RMSLE by horizon band (four-origin mean), selected models',
     bands[bands.index.get_level_values('model').isin(['L', 'L+S', 'E4', 'L4', 'HA14', 'W'])].round(4))
# ---- paired contrasts ----
g = s.groupby(['dataset', 'scenario', 'origin', 'model', 'building_id', 'meter', 'site_id'], as_index=False)[['n', 'sse']].sum().rename(columns={'model': 'method'})
AB = [('E3', 'L'), ('E4', 'L'), ('H4', 'L'), ('L4', 'L'), ('H4', 'L4')]
rows = []; rows9 = []
for ds, cl in [('bdg2017', 'site_id'), ('cofactor2021', 'building_id')]:
    for scen in SCEN:
        gg = g[(g.dataset == ds) & (g.scenario == scen)]
        if gg.empty:
            continue
        have = set(gg.method); origins = sorted(gg.origin.unique())
        if all(a in have and c in have for a, c in AB):
            for end, og in [('January', origins[:1]), ('four-origin', origins)]:
                for cand, ctrl in AB:
                    r = st.paired(gg, cl, cand, ctrl, og, 5); r.update(weather=scen, dataset=ds, endpoint=end); rows.append(r)
        if all(a in have and c in have for a, c in st.CONTRASTS):
            for cand, ctrl in st.CONTRASTS:
                r = st.paired(gg, cl, cand, ctrl, origins, len(st.CONTRASTS)); r.update(weather=scen, dataset=ds, endpoint='four-origin'); rows9.append(r)
cols = ['weather', 'dataset', 'endpoint', 'contrast', 'clusters', 'control_rmsle', 'candidate_rmsle', 'gain_pct', 'lo', 'hi', 'signflip_p']
ab = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
ab.to_csv(O / 'retro_all_ab_family.csv', index=False)
ref_path = HERE.parent / 'outputs/A_B_paired_intervals.csv'
if ref_path.exists() and len(ab):
    ref = pd.read_csv(ref_path); m = ab.merge(ref, on=['weather', 'dataset', 'endpoint', 'contrast'], suffixes=('', '_ref'))
    worst = float(np.abs(m[['gain_pct', 'lo', 'hi']].to_numpy() - m[['gain_pct_ref', 'lo_ref', 'hi_ref']].to_numpy()).max()) if len(m) else float('nan')
    lines.append(f'check against experiments A/B (observed and proxy rows, {len(m)} contrasts): largest absolute difference {worst:.3g}\n')
    assert len(m) == 0 or worst < 1e-6, 'recomputed A/B contrasts differ from outputs/A_B_paired_intervals.csv'
ab[ab.weather == 'exante'].drop(columns=['clusters', 'signflip_p']).to_csv(O / 'exante_retro_ab_family.csv', index=False)
f9 = pd.DataFrame(rows9, columns=cols) if rows9 else pd.DataFrame(columns=cols); f9.to_csv(O / 'retro_all_family9.csv', index=False)
if len(ab):
    show('A/B family (gain %, Bonferroni over 5 per end point and setting; sign-flip p)', ab.set_index(['dataset', 'endpoint', 'contrast', 'weather'])[['gain_pct', 'lo', 'hi', 'signflip_p']].round(3))
if len(f9):
    show('Nine contrasts of the prospective protocol, four-origin (Bonferroni over 9)', f9.set_index(['dataset', 'contrast', 'weather'])[['gain_pct', 'lo', 'hi', 'signflip_p']].round(3))
# ---- energy read-outs ----
e = s.groupby(['dataset', 'scenario', 'model', 'origin', 'building_id', 'meter', 'site_id'], as_index=False)[['n', 'y', 'yhat', 'res', 'res2']].sum()
e['group'] = np.where(e.dataset == 'bdg2017', 'BDG2 ' + e.meter.map({0: 'electricity', 1: 'chilled water', 2: 'steam', 3: 'hot water'}), 'COFACTOR')
agg = e.groupby(['scenario', 'group', 'model', 'origin'])[['y', 'yhat']].sum(); agg['bias'] = 100 * (agg.yhat / agg.y - 1)
e['ybar'] = e.y / e.n; ok = (e.n >= 168) & (e.ybar > 0)
e['cv'] = np.where(ok, 100 * np.sqrt(e.res2 / e.n) / e.ybar, np.nan); e['nmbe'] = np.where(ok, 100 * e.res / (e.n * e.ybar), np.nan)
e['g14'] = (e.cv <= 30) & (e.nmbe.abs() <= 10); e['within10'] = e.nmbe.abs() <= 10
stt = e[ok].groupby(['scenario', 'group', 'model', 'origin']).agg(g14=('g14', 'mean'), within10=('within10', 'mean'), nmbe_median=('nmbe', 'median'), cv_median=('cv', 'median'))
stt[['g14', 'within10']] *= 100
energy = pd.concat([agg.bias.groupby(['scenario', 'group', 'model']).mean().rename('bias'),
                    agg.bias.abs().groupby(['scenario', 'group', 'model']).mean().rename('abs_bias'),
                    stt.groupby(['scenario', 'group', 'model']).mean()], axis=1)
energy.to_csv(O / 'retro_all_energy.csv')
for col, title in [('bias', 'Portfolio energy bias % (mean of four origins; negative = under-forecast)'),
                   ('abs_bias', 'Mean over origins of the absolute portfolio bias %'),
                   ('nmbe_median', 'Median stream NMBE % (positive = under-forecast)'), ('within10', 'Share of streams with |NMBE| <= 10 %'),
                   ('g14', 'Share of streams inside the Guideline 14 hourly limits %'), ('cv_median', 'Median CV(RMSE) %')]:
    t = energy[col].unstack('model').reindex(columns=ORDER).reindex(SCEN, level='scenario')
    show(title, t.round(1) if col not in ('bias', 'abs_bias') else t.map(lambda v: f'{v:.1f}' if abs(v) < 1e4 else f'{v:.2e}'))
(O / 'retro_all_summary.txt').write_text('\n'.join(lines), encoding='utf8'); print('\n'.join(lines))
