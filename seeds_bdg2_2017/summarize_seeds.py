"""F / T2-3: tables of the seed variation (reads outputs/seed_stream_band_sse.csv written by score_seeds.py)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / 'outputs'
sys.path.insert(0, str(HERE.parent / 'T1A_unseen'))
import summarize_t1a as T            # paired cluster bootstrap identical to paired_cluster_intervals_v1 (self-test in that file)
g = pd.read_csv(OUT / 'seed_stream_band_sse.csv', dtype={'variant': str})
ORIGINS = sorted(g.origin.unique()); MODELS = ['L', 'H', 'L+S', 'E3', 'E4', 'H4', 'L4', 'HA14']; SEEDS = ['20261009', '20261010', '20261011']
lines = []


def say(*a):
    text = ' '.join(str(x) for x in a); print(text, flush=True); lines.append(text)


o = g.groupby(['scenario', 'variant', 'model', 'origin'], as_index=False)[['n', 'sse']].sum()
o['rmsle'] = np.sqrt(o.sse / o.n)
tab = o.pivot_table(index=['scenario', 'variant', 'model'], columns='origin', values='rmsle')
tab['four_origin'] = tab[ORIGINS].mean(axis=1); tab = tab.rename(columns={ORIGINS[0]: 'January'})
tab.to_csv(OUT / 'seed_rmsle_by_variant.csv')
rows = []
for scen in ['observed', 'proxy']:
    for end in ['January', 'four_origin']:
        for m in MODELS:
            v = np.array([tab.loc[(scen, s, m), end] for s in SEEDS]); ref = np.array([tab.loc[(scen, s, 'L'), end] for s in SEEDS])
            gain = 100 * (1 - v / ref)
            rows.append(dict(scenario=scen, endpoint=end, model=m, seed20261009=v[0], seed20261010=v[1], seed20261011=v[2],
                             mean=v.mean(), sd=v.std(ddof=1), three_seed_mean_model=tab.loc[(scen, 'mean3', m), end],
                             gain_vs_L_seed20261009=gain[0], gain_vs_L_seed20261010=gain[1], gain_vs_L_seed20261011=gain[2],
                             gain_vs_L_mean=gain.mean(), gain_vs_L_sd=gain.std(ddof=1),
                             gain_vs_L_three_seed_mean_model=100 * (1 - tab.loc[(scen, 'mean3', m), end] / tab.loc[(scen, 'mean3', 'L'), end])))
s = pd.DataFrame(rows); s.to_csv(OUT / 'seed_summary.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.4f}'.format):
    say('=== BDG2 2017: RMSLE with each seed of the tree experts (S, C, T sealed) ===')
    say(s[['scenario', 'endpoint', 'model', 'seed20261009', 'seed20261010', 'seed20261011', 'mean', 'sd', 'three_seed_mean_model']].to_string(index=False))
    say('\n=== gain over LightGBM of the same seed variant (%) ===')
    say(s[['scenario', 'endpoint', 'model', 'gain_vs_L_seed20261009', 'gain_vs_L_seed20261010', 'gain_vs_L_seed20261011', 'gain_vs_L_mean', 'gain_vs_L_sd',
           'gain_vs_L_three_seed_mean_model']].to_string(index=False))
# paired intervals by seed variant, same contrasts and Bonferroni family as experiment A/B (summarize_r1_abd.py)
rows = []
for scen in ['observed', 'proxy']:
    for variant in SEEDS + ['mean3']:
        d = g[(g.scenario == scen) & (g.variant == variant)].rename(columns={'model': 'method'})
        for end, origins in [('January', ORIGINS[:1]), ('four_origin', ORIGINS)]:
            for cand, ctrl in [('E4', 'L'), ('E3', 'L'), ('H4', 'L'), ('L4', 'L'), ('H4', 'L4')]:      # the A/B family of the revision (5 per endpoint and weather)
                r = T.paired(d, 'site_id', cand, ctrl, origins, 5); r.update(scenario=scen, variant=variant, endpoint=end); rows.append(r)
p = pd.DataFrame(rows); p.to_csv(OUT / 'seed_paired_intervals.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.4f}'.format):
    say('\n=== paired cluster bootstrap (16 sites, 10,000 draws, Bonferroni over 5), by seed variant ===')
    say(p[['scenario', 'endpoint', 'variant', 'contrast', 'control_rmsle', 'candidate_rmsle', 'gain_pct', 'lo', 'hi', 'signflip_p']].to_string(index=False))
(OUT / 'seed_summary.txt').write_text('\n'.join(lines), encoding='utf-8')
