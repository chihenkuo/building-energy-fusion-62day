r"""Write build/values.tex: every number that the revised text prints through \val{key}.

Each value is read from a result file of the revision (never typed here).  A key whose source file does not exist
yet is simply left out; the manuscript then shows the key in red.  build/values_sources.csv lists key, value and source.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
V = {}          # key -> (text, source)


def put(key, text, source):
    assert key not in V, key
    assert all(c.isalnum() or c == '_' for c in key), key
    V[key] = (str(text), str(source))


def data_facts():
    p = HERE / 'values/data_facts.json'
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding='utf-8')); src = 'manuscript_r1/values/data_facts.json'
    put('bnc_streams', d['BNC']['streams'], src); put('bnc_buildings', d['BNC']['buildings'], src); put('bnc_sites', d['BNC']['sites'], src)
    put('bnc_streams_new_sites', d['BNC']['streams_at_new_sites'], src)
    for m, name in {'0': 'elec', '1': 'chw', '2': 'steam', '3': 'hw'}.items():
        put(f'bnc_streams_{name}', d['BNC']['streams_by_meter'][m], src)
    put('c22_buildings', d['C22']['2022-01-01']['complete_window'], src)
    osl = {v['complete_window'] for v in d['OSL'].values()}
    assert len(osl) == 1
    put('osl_buildings', osl.pop(), src)


def weather_quality():
    p = REV / 'T1B_scenario/outputs/weather_quality_summary.csv'
    if not p.exists():
        return
    import pandas as pd
    g = pd.read_csv(p); src = 'T1B_scenario/outputs/weather_quality_summary.csv (summarize_weather_quality.py)'
    names = {'bdg2017': 'bdg', 'cofactor2021': 'cof', 'C22': 'c22', 'OSL': 'osl', 'BNC': 'bnc'}
    bands = {'d1_7': 'd1', 'd8_14': 'd8', 'd15_28': 'd15', 'd29_62': 'd29'}
    for r in g.itertuples():
        put(f'wq_{names[r.dataset]}_{"x" if r.scenario == "exante" else "p"}_{bands[r.band]}', f'{r.mae:.1f}', src)
    s = g.drop_duplicates('dataset').set_index('dataset')
    for ds, short in names.items():
        put(f'wq_{short}_sites_proxy', int(s.loc[ds, 'sites'] - s.loc[ds, 'sites_with_forecast']), src)


def capacity_search():
    p = REV / 'T2_5_7_hyperparams_costs/verified_facts.json'
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding='utf-8')); src = 'stage3/capacity_search/run_v1/all_family_scores.json via verified_facts.json'
    for row in d['capacity_scores_raw']:
        if row['backend'] == 'lgb':
            put(f'cap_lgb{row["capacity"]}', f'{row["scores"]["non_es"]["rmsle"]:.4f}', src)


MINUS = '$-$'


def num(x, d=1):
    s = f'{abs(x):.{d}f}'
    return (MINUS if x < 0 and float(s) != 0 else '') + s


def short(contrast):
    return contrast.replace(' vs ', 'v').replace('+', 'p').replace(' ', '')


def paired_ab():
    p = REV / 'T2_6_signflip/signflip_and_bootstrap.csv'            # experiments A/B with the sign-flip test added
    if not p.exists():
        return
    import pandas as pd
    a = pd.read_csv(p); src = 'T2_6_signflip/signflip_and_bootstrap.csv'
    for r in a.itertuples():
        k = f'ab_{"obs" if r.weather == "observed" else "prx"}_{"bdg" if r.dataset == "bdg2017" else "cof"}_{"jan" if r.endpoint == "January" else "four"}_{short(r.contrast)}'
        put(k + '_gain', num(r.gain_pct), src); put(k + '_lo', num(r.lo), src); put(k + '_hi', num(r.hi), src)
        put(k + '_p', ('$<$0.001' if r.signflip_p < 0.001 else f'{r.signflip_p:.3f}'), src)
    fus = a[(a.dataset == 'bdg2017') & a.contrast.isin(['E3 vs L', 'E4 vs L', 'H4 vs L', 'L4 vs L'])]
    put('ab_bdg_fusion_max_p', f'{fus.signflip_p.max():.3f}', src)
    cof = a[(a.dataset == 'cofactor2021') & a.contrast.isin(['E3 vs L', 'E4 vs L'])]
    put('ab_cof_e3e4_min_p', f'{cof.signflip_p.min():.2f}', src)
    h = a[a.contrast == 'H4 vs L4']
    put('ab_h4l4_max_abs', f'{h.gain_pct.abs().max():.1f}', src)


def seed_variation():
    p = REV / 'F_multiseed/outputs/seed_summary.csv'
    if not p.exists():
        return
    import pandas as pd
    s = pd.read_csv(p); src = 'F_multiseed/outputs/seed_summary.csv'; o = s[s.scenario == 'observed']
    put('seed_max_sd', f'{o["sd"].max():.3f}', src)
    for end, e in [('January', 'jan'), ('four_origin', 'four')]:
        for m in ('E4', 'L4'):
            r = o[(o.model == m) & (o.endpoint == end)].iloc[0]; k = f'seed_{m.lower()}_gain'
            put(f'{k}_{e}', f'{r.gain_vs_L_mean:.2f}', src); put(f'{k}_sd_{e}', f'{r.gain_vs_L_sd:.2f}', src)


def cost():
    p = REV / 'T2_5_7_hyperparams_costs/cost_table_observed.csv'
    if not p.exists():
        return
    import pandas as pd
    c = pd.read_csv(p); src = 'T2_5_7_hyperparams_costs/cost_table_observed.csv; T1C_towt/forecasts/*/observed_weather_W.json'
    for name, s in [('BDG2 2017', 'bdg'), ('COFACTOR 2021', 'cof')]:
        m = c[c.dataset == name][['L', 'H', 'C', 'T']].mean()
        for k in ['L', 'H', 'C', 'T']:
            put(f'cost_{s}_{k}', f'{m[k] / 60:.0f}' if s == 'bdg' else f'{m[k] / 60:.1f}', src)
        put(f'cost_{s}_ratio_E3', f'{(m.L + m.C) / m.L:.1f}', src); put(f'cost_{s}_ratio_E4', f'{(m.L + m.C + m["T"]) / m.L:.1f}', src)
    for ds, s in [('bdg2017', 'bdg'), ('cofactor2021', 'cof')]:
        secs = [json.loads(f.read_text(encoding='utf-8'))['seconds'] for f in sorted((REV / 'T1C_towt/forecasts' / ds).glob('*/observed_weather_W.json'))]
        put(f'cost_{s}_W', f'{sum(secs) / len(secs) / 60:.0f}' if s == 'bdg' else f'{sum(secs) / len(secs) / 60:.1f}', src)


def exposure():
    p = REV / 'outputs/I_did_documented_vs_other.csv'; q = REV / 'outputs/I_contrasts_by_stratum.csv'
    if not (p.exists() and q.exists()):
        return
    import pandas as pd
    d = pd.read_csv(p); src = 'outputs/I_did_documented_vs_other.csv'
    for r in d[d.weather == 'observed'].itertuples():
        k = f'did_{"jan" if r.endpoint == "January" else "four"}_{short(r.contrast)}'
        put(k, num(r.did_pp), src); put(k + '_lo', num(r.lo), src); put(k + '_hi', num(r.hi), src)
    c = pd.read_csv(q); src = 'outputs/I_contrasts_by_stratum.csv'
    sel = c[(c.weather == 'observed') & (c.endpoint == 'four-origin')]
    for r in sel.itertuples():
        if r.contrast in ('E3 vs L+S', 'L+S vs L', 'E4 vs L') and r.stratum in ('all', 'cofactor'):
            k = f'exp_{"bdg" if r.dataset == "bdg2017" else "cof"}_{short(r.contrast)}'
            put(k, num(r.gain_pct), src)
            if pd.notna(r.lo):
                put(k + '_lo', num(r.lo), src); put(k + '_hi', num(r.hi), src)


def family9():
    p = REV / 'T1B_scenario/outputs/exante_retro_contrasts.csv'        # T1-A family of nine contrasts, four-origin, retrospective sets
    if not p.exists():
        return
    import pandas as pd
    a = pd.read_csv(p); src = 'T1B_scenario/outputs/exante_retro_contrasts.csv'
    w = {'observed': 'obs', 'exante': 'xan', 'proxy': 'prx'}
    for r in a.itertuples():
        if pd.isna(r.gain_pct):
            continue
        k = f'x9_{"bdg" if r.dataset == "bdg2017" else "cof"}_{w[r.weather]}_{short(r.contrast)}'
        put(k + '_gain', num(r.gain_pct), src)
        if pd.notna(r.lo):
            put(k + '_lo', num(r.lo), src); put(k + '_hi', num(r.hi), src)


def retro_all():
    """Unified retrospective scoring (three weather settings): RMSLE, nine-contrast family, energy read-outs."""
    import pandas as pd
    base = REV / 'T1B_scenario/outputs'; w = {'observed': 'obs', 'exante': 'xan', 'proxy': 'prx'}
    d2 = {'bdg2017': 'bdg', 'cofactor2021': 'cof'}
    p = base / 'retro_all_rmsle.csv'
    if p.exists():
        r = pd.read_csv(p); src = 'T1B_scenario/outputs/retro_all_rmsle.csv'
        for row in r.itertuples():
            k = f'rm_{d2[row.dataset]}_{w[row.scenario]}_{row.model.replace("+", "p")}'
            for col, tag in [('January', 'jan'), ('four_origin', 'four'), ('d1_7', 'd1'), ('d8_28', 'd8'), ('d29_62', 'd29')]:
                v = getattr(row, col)
                if pd.notna(v):
                    put(f'{k}_{tag}', f'{v:.3f}', src)
        # change of the four-origin RMSLE relative to observed weather (%)
        four = r.set_index(['dataset', 'scenario', 'model']).four_origin
        for (ds, scen, model), v in four.items():
            if scen != 'observed' and pd.notna(v):
                put(f'rmchg_{d2[ds]}_{w[scen]}_{model.replace("+", "p")}', f'{100 * (v / four[(ds, "observed", model)] - 1):.1f}', src)
    p = base / 'retro_all_family9.csv'
    if p.exists():
        a = pd.read_csv(p); src = 'T1B_scenario/outputs/retro_all_family9.csv'
        for row in a.itertuples():
            k = f'f9_{d2[row.dataset]}_{w[row.weather]}_{short(row.contrast)}'
            put(k + '_gain', num(row.gain_pct), src); put(k + '_lo', num(row.lo), src); put(k + '_hi', num(row.hi), src)
    p = base / 'retro_all_energy.csv'
    if p.exists():
        e = pd.read_csv(p); src = 'T1B_scenario/outputs/retro_all_energy.csv'
        g2 = {'BDG2 electricity': 'el', 'BDG2 steam': 'st', 'BDG2 chilled water': 'cw', 'BDG2 hot water': 'hw', 'COFACTOR': 'cof'}
        for row in e.itertuples():
            k = f'en_{w[row.scenario]}_{g2[row.group]}_{row.model.replace("+", "p")}'
            if pd.notna(row.bias) and abs(row.bias) < 1e4:
                put(k + '_bias', num(row.bias), src); put(k + '_abs', num(row.abs_bias), src)
            for col, tag in [('within10', 'w10'), ('g14', 'g14'), ('nmbe_median', 'nmbe'), ('cv_median', 'cv')]:
                v = getattr(row, col)
                if pd.notna(v):
                    put(f'{k}_{tag}', num(v), src)


def towt_windows():
    """Largest absolute bias of the TOWT totals over the four BDG2 2017 windows (observed weather)."""
    import pandas as pd
    p = REV / 'T1B_scenario/outputs/retro_all_stream_bdg2017.csv'
    if not p.exists():
        return
    d = pd.read_csv(p, usecols=['meter', 'scenario', 'origin', 'model', 'y', 'yhat'])
    d = d[(d.scenario == 'observed') & (d.model == 'W')].groupby(['meter', 'origin'])[['y', 'yhat']].sum()
    m = (100 * (d.yhat / d.y - 1)).abs().groupby('meter').max(); src = 'T1B_scenario/outputs/retro_all_stream_bdg2017.csv'
    for k, t in {0: 'el', 1: 'cw', 2: 'st', 3: 'hw'}.items():
        put(f'en_obs_{t}_W_max', num(m[k]), src)


def guard():
    """Forecasts above the cap in the retrospective sets (T1C_towt/summarize_guard_retro.py)."""
    import pandas as pd
    p = REV / 'T1C_towt/outputs/guard_retro_above_cap_classes.csv'
    if not p.exists():
        return
    c = pd.read_csv(p).set_index(['scenario', 'dataset', 'expert']); src = 'T1C_towt/outputs/guard_retro_above_cap_classes.csv'
    put('guard_C_over1000_obs', int(c.loc[('observed', 'bdg2017', 'C'), 'ratio_over_1000']), src)
    put('guard_C_over1000_prx', int(c.loc[('proxy', 'bdg2017', 'C'), 'ratio_over_1000']), src)
    others = c.loc[[k for k in c.index if k[2] != 'C'], 'ratio_over_1000']
    put('guard_others_over1000', int(others.sum()), src)
    put('guard_T_maxratio_obs', f'{c.loc[("observed", "bdg2017", "T"), "largest_ratio"]:.0f}', src)
    put('guard_cof_C_maxratio', f'{c.loc[("observed", "cofactor2021", "C"), "largest_ratio"]:.1f}', src)
    put('guard_stream_origins_bdg', '9,520', 'four origins times 2,380 meters (Table 1)')


def ratio_calibration():
    """Experiment D (prequential ratio calibration), April, July and October origins."""
    import pandas as pd
    p = REV / 'outputs/D_bias_by_group.csv'; q = REV / 'outputs/D_g14.csv'
    if not (p.exists() and q.exists()):
        return
    b = pd.read_csv(p).set_index(['scenario', 'group', 'm']); src = 'outputs/D_bias_by_group.csv'
    for g, tag in [('BDG2 m0', 'el'), ('BDG2 m1', 'cw'), ('BDG2 m2', 'st'), ('BDG2 m3', 'hw'), ('COFACTOR', 'cof')]:
        put(f'cal_{tag}_E4_none', num(b.loc[('observed', g, 'E4'), 'none']), src); put(f'cal_{tag}_E4_stream', num(b.loc[('observed', g, 'E4'), 'stream']), src)
    g = pd.read_csv(q, header=[0, 1], index_col=[0, 1, 2]); src = 'outputs/D_g14.csv'
    for ds, tag in [('bdg2017', 'bdg'), ('cofactor2021', 'cof')]:
        put(f'cal_{tag}_E4_g14_none', f'{g.loc[("observed", ds, "E4"), ("g14", "none")]:.1f}', src)
        put(f'cal_{tag}_E4_g14_stream', f'{g.loc[("observed", ds, "E4"), ("g14", "stream")]:.1f}', src)


def t1a_times():
    p = HERE / 'values/t1a_times.json'
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding='utf-8')); src = 'manuscript_r1/values/t1a_times.json'
    for k, v in d.items():
        put(k, v, src)


def prospective():
    """T1-A: results of the one scoring run (T1A_unseen/scores).  Keys p_<code>_<weather>_... ; weather obs / xan / prx."""
    S = REV / 'T1A_unseen/scores'
    if not (S / 'T1A_contrasts.csv').exists():
        return
    import pandas as pd
    w = {'observed_weather': 'obs', 'exante_weather': 'xan', 'past_weather_proxy': 'prx'}
    prim = {'C22': 'January', 'OSL': 'four-origin', 'BNC': 'four-origin'}
    main_cluster = {'C22': 'building_id', 'OSL': 'building_id', 'BNC': 'site_id'}
    c = pd.read_csv(S / 'T1A_contrasts.csv'); src = 'T1A_unseen/scores/T1A_contrasts.csv'
    for r in c.itertuples():
        if r.endpoint != prim[r.code] or r.cluster.split(' ')[0] != main_cluster[r.code] or 'sensitivity' in r.cluster:
            continue
        k = f'p_{r.code.lower()}_{w[r.weather]}_{short(r.contrast)}'
        put(k + '_gain', num(r.gain_pct), src); put(k + '_lo', num(r.lo), src); put(k + '_hi', num(r.hi), src)
        put(k + '_p', f'{r.signflip_p:.3f}' if r.signflip_p >= 0.001 else '$<$0.001', src)
        put(k + '_n', int(r.clusters), src)
    rm = pd.read_csv(S / 'T1A_rmsle.csv'); src = 'T1A_unseen/scores/T1A_rmsle.csv'
    for r in rm.to_dict('records'):
        if r['endpoint'] != prim[r['code']]:
            continue
        for m in ['L', 'S', 'C', 'T', 'H', 'L+S', 'E3', 'E4', 'L4', 'H4', 'HA14', 'W', 'E4n', 'E5n', 'E3w', 'E4g', 'E5g']:
            put(f'p_{r["code"].lower()}_{w[r["weather"]]}_rmsle_{short(m)}', f'{r[m]:.3f}', src)
    ns = pd.read_csv(S / 'stream_native.csv', usecols=['code', 'building_id', 'site_id', 'meter', 'n', 'method', 'weather', 'origin'])
    b = ns[(ns.code == 'BNC') & (ns.method == 'L') & (ns.weather == 'observed_weather') & (ns.n > 0)]
    src = 'T1A_unseen/scores/stream_native.csv'
    put('p_bnc_sites_scored', b.site_id.nunique(), src); put('p_bnc_buildings_scored', b.building_id.nunique(), src)
    put('p_bnc_streams_scored', b.groupby(['building_id', 'meter']).ngroups, src)
    en = pd.read_csv(S / 'T1A_energy.csv'); src = 'T1A_unseen/scores/T1A_energy.csv'
    for r in en.itertuples():
        k = f'p_{r.code.lower()}_{w[r.weather]}_{short(r.method)}'
        put(k + '_bias', num(r.bias_pct), src); put(k + '_abs', num(r.abs_bias_pct), src); put(k + '_g14', num(r.g14, 0), src)
    st = pd.read_csv(S / 'T1A_bnc_strata.csv'); src = 'T1A_unseen/scores/T1A_bnc_strata.csv'
    tag = {'electricity, documented sites': 'docel', 'electricity, other sites': 'othel', 'new sites (Mouse, Shrew, Swan)': 'newsite',
           'sites in competition data': 'oldsite', 'eligible at origin': 'elig', 'fallback at origin': 'fallback'}
    for r in st.to_dict('records'):
        if r['stratum'] not in tag:
            continue
        k = f'p_bnc_{w[r["weather"]]}_{tag[r["stratum"]]}'
        put(k + '_streams', int(r['streams']), src)
        for m in ['L', 'E4']:
            put(k + f'_rmsle_{m}', f'{r[m]:.3f}', src)
        put(k + '_E4vL_gain', num(float(r['E4 vs L'].split(' ')[0])), src)



DEEP = REV / 'T2_4_deep_models/scores/20261223_130640/summary'
SHORT = {'LSTM': 'lstm', 'TSMixer': 'tsmixer', 'xLSTM_mLSTM': 'xlstm', 'PatchTST': 'patchtst', 'LightGBM': 'lgb', 'TimesNet': 'timesnet', 'NHITS': 'nhits', 'TCN': 'tcn'}


def deep_models():
    """T2-4: three seeds of 16 trainable families, equal-budget grid, development fusions with three tree seeds."""
    if not (DEEP / 'hpo_only.csv').exists():
        return
    import pandas as pd
    s = pd.read_csv(DEEP / 'seeds_default.csv'); rel = 'T2_4_deep_models/scores/20261223_130640/summary/'
    tag = {'main': 'ash', 'external': 'cub'}
    for ds, g in s.groupby('dataset'):
        t = tag[ds]; best = g.loc[g['mean'].idxmin()]
        put(f'dl_{t}_best_gain', num(best.gain_pct), rel + 'seeds_default.csv'); put(f'dl_{t}_n_better', int((g.gain_pct > 0).sum()), rel + 'seeds_default.csv')
        put(f'dl_{t}_sd_median', f'{g.sd.median():.3f}', rel + 'seeds_default.csv'); put(f'dl_{t}_sd_max', f'{g.sd.max():.3f}', rel + 'seeds_default.csv')
        for r in g.itertuples():
            if r.family in SHORT:
                put(f'dl_{t}_{SHORT[r.family]}_gain', num(r.gain_pct), rel + 'seeds_default.csv')
                put(f'dl_{t}_{SHORT[r.family]}_gain_s1', num(r.gain_seed_20261009), rel + 'seeds_default.csv')
    h = pd.read_csv(DEEP / 'hpo_only.csv')
    for r in h.itertuples():
        k = f'hp_{tag[r.dataset]}_{SHORT[r.family]}'; src = rel + 'hpo_only.csv'
        put(k + '_change', num(-r.change_pct), src)                                    # positive = tuning reduced the RMSLE
        put(k + '_def', f'{r.default_mean:.4f}', src); put(k + '_tuned', f'{r.tuned_mean:.4f}', src)
        put(k + '_defsd', f'{r.default_sd:.4f}', src); put(k + '_tunedsd', f'{r.tuned_sd:.4f}', src)
        put(k + '_vstuned', num(r.tuned_gain_vs_tuned_lgb), src); put(k + '_vsdef', num(r.tuned_gain_vs_default_lgb), src)
    for ds, t in tag.items():
        g = h[(h.dataset == ds) & (h.family != 'LightGBM')].tuned_gain_vs_tuned_lgb; assert (g < 0).all()
        put(f'hpx_{t}_min', num(g.abs().min()), rel + 'hpo_only.csv'); put(f'hpx_{t}_max', num(g.abs().max()), rel + 'hpo_only.csv')
    c = pd.read_csv(DEEP / 'selection_counts.csv'); cols = [f'c{i}' for i in range(8)]
    put('sel_total', int(c[cols].to_numpy().sum()), rel + 'selection_counts.csv'); put('sel_long', int(c[cols[4:]].to_numpy().sum()), rel + 'selection_counts.csv')
    put('sel_default', int(c.c0.sum()), rel + 'selection_counts.csv')
    p = pd.read_csv(DEEP / 'steps_at_cap.csv'); g = p[p.family.isin(['LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST'])]
    for cap, t in [(200, 'short'), (1000, 'long')]:
        q = g[g.cap == cap]; put(f'cap_{t}_jobs', int(q.jobs.sum()), rel + 'steps_at_cap.csv'); put(f'cap_{t}_hit', int(q.at_cap.sum()), rel + 'steps_at_cap.csv')
    f = pd.read_csv(REV / 'T2_4_deep_models/lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv'); src = 'T2_4_deep_models/lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv'
    for r in f.itertuples():
        k = f'dv_{tag[r.dataset]}_{r.tree}_{r.model.replace("+", "p")}'
        put(k, f'{r.mean:.4f}', src); put(k + '_sd', f'{r.sd:.4f}', src); put(k + '_gain', num(r.gain_vs_same_tree), src); put(k + '_gainsd', f'{r.gain_vs_same_tree_sd:.1f}', src)
        put(k + '_gain0', num(r.gain_vs_L0), src); put(k + '_gain0sd', f'{r.gain_vs_L0_sd:.1f}', src)
    # models without a training seed and single runs, relative to the three-seed mean of LightGBM (Figure 2)
    d = pd.read_csv(HERE / 'figures/Fig2_r1_data.csv'); src = 'manuscript_r1/figures/Fig2_r1_data.csv (fig2_r1.py)'
    name = {'Hurdle (H)': 'H', 'TimesFM 3.0 (T)': 'T', 'Chronos-2 (C)': 'C', 'Weekly profile (S)': 'S', 'Chronos-2 fine-tuned': 'Cft', '½L+½S': 'LpS'}
    for r in d.itertuples():
        if r.model in name and pd.notna(r.gain):
            put(f'f2_{"ash" if r.dataset == "ASHRAE" else "cub"}_{name[r.model]}', num(r.gain), src)


def development_rules():
    """L4 and HA14 on the three development sets, stored forecasts (H_horizon_rule); H4 of the submitted Table 3."""
    import pandas as pd
    p = REV / 'H_horizon_rule/outputs/ha_dev_scores_equal_origin.csv'
    d = pd.read_csv(p); d = d[d.scenario == 'observed_weather'].set_index(['dataset', 'model']).rmsle; src = 'H_horizon_rule/outputs/ha_dev_scores_equal_origin.csv'
    for ds, t in [('ashrae2016', 'ash'), ('cubems2019', 'cub'), ('cofactor2020', 'cof20')]:
        for m in ['L', 'E3', 'E4', 'L4', 'HA14']:
            put(f'hd_{t}_{m}', f'{d[(ds, m)]:.4f}', src)
        put(f'hd_{t}_L4vL', num(100 * (1 - d[(ds, 'L4')] / d[(ds, 'L')])), src); put(f'hd_{t}_E4vL', num(100 * (1 - d[(ds, 'E4')] / d[(ds, 'L')])), src)
    h4 = {'ash': 0.9610, 'cub': 0.3450}                                                 # Table 3 of the submitted manuscript
    put('hd_ash_H4vL4', num(100 * (1 - h4['ash'] / d[('ashrae2016', 'L4')])), src + '; submitted Table 3'); put('hd_cub_H4vL4', num(100 * (1 - h4['cub'] / d[('cubems2019', 'L4')])), src + '; submitted Table 3')


def rule_choice():
    """J_rule_choice/choose_rule.py: the 17 windows (data set x origin) of the five validation sets."""
    import numpy as np
    import pandas as pd
    p = REV / 'J_rule_choice/outputs/by_window.csv'
    r = pd.read_csv(p); src = 'J_rule_choice/outputs/by_window.csv'
    for scen, t in [('observed', 'obs'), ('exante', 'xan'), ('proxy', 'prx')]:
        q = r[r.scenario == scen]; put(f'win_{t}_n', len(q), src)
        for m in ['E4', 'L4', 'HA14']:
            g = 100 * (1 - q[m] / q.L)
            put(f'win_{t}_{m}_better', int((g > 0).sum()), src); put(f'win_{t}_{m}_min', num(g.min()), src); put(f'win_{t}_{m}_max', num(g.max()), src); put(f'win_{t}_{m}_loss', num(max(0, -g.min())), src)
        lo = q[q.ratio_S_L >= 1]; hi = q[q.ratio_S_L < 1]
        put(f'win_{t}_ge_n', len(lo), src); put(f'win_{t}_ge_L4', int((lo.L4 < lo.E4).sum()), src)
        put(f'win_{t}_lt_n', len(hi), src); put(f'win_{t}_lt_E4', int((hi.E4 < hi.L4).sum()), src)
        z = q.dropna(subset=['prev_ratio']); good = np.where(z.prev_ratio < 1, z.E4 < z.L4, z.L4 < z.E4)
        put(f'win_{t}_prev_n', len(z), src); put(f'win_{t}_prev_ok', int(good.sum()), src)
    g = pd.read_csv(REV / 'J_rule_choice/outputs/g14_bdg2017.csv').set_index('model')
    for m in ['L', 'E4', 'L4', 'HA14']:
        put(f'g14_bdg_obs_{m}', f'{g.loc[m, "observed"]:.1f}', 'J_rule_choice/outputs/g14_bdg2017.csv')


def derived_text_values():
    """Ranges and shares quoted in the text, computed from the result files (no hand arithmetic)."""
    import pandas as pd
    r = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_rmsle.csv').set_index(['dataset', 'scenario', 'model']).four_origin; src = 'T1B_scenario/outputs/retro_all_rmsle.csv'
    fus = ['L+S', 'E3', 'E4', 'H4', 'L4', 'HA14']
    for ds, t in [('bdg2017', 'bdg'), ('cofactor2021', 'cof')]:
        for sc, w in [('exante', 'xan'), ('proxy', 'prx')]:
            c = [100 * (r[(ds, sc, m)] / r[(ds, 'observed', m)] - 1) for m in fus]
            put(f'wfus_{t}_{w}_min', f'{min(c):.1f}', src); put(f'wfus_{t}_{w}_max', f'{max(c):.1f}', src)
        put(f'wshare_{t}', f'{100 * (r[(ds, "exante", "L")] - r[(ds, "observed", "L")]) / (r[(ds, "proxy", "L")] - r[(ds, "observed", "L")]):.0f}', src)
    a = pd.concat([pd.read_csv(REV / 'outputs/A_B_paired_intervals.csv'), pd.read_csv(REV / 'T1B_scenario/outputs/exante_retro_ab_family.csv')], ignore_index=True); src = 'outputs/A_B_paired_intervals.csv; T1B_scenario/outputs/exante_retro_ab_family.csv'
    x = a[(a.weather == 'exante') & (a.dataset == 'cofactor2021') & (a.endpoint == 'four-origin') & (a.contrast == 'H4 vs L')]; assert len(x) == 1 and x.iloc[0].lo > 0
    put('xab_cof_H4vL_gain', num(x.iloc[0].gain_pct), src)
    f1 = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_ab_family.csv'); s2 = 'T1B_scenario/outputs/retro_all_ab_family.csv'
    assert set(f1.weather) == {'observed', 'exante', 'proxy'} and f1.signflip_p.notna().all()
    put('sf_bdg_max_p', f"{f1[(f1.dataset == 'bdg2017') & f1.contrast.isin(['E3 vs L', 'E4 vs L', 'H4 vs L', 'L4 vs L'])].signflip_p.max():.3f}", s2)
    put('sf_cof_e3e4_min_p', f"{f1[(f1.dataset == 'cofactor2021') & f1.contrast.isin(['E3 vs L', 'E4 vs L'])].signflip_p.min():.2f}", s2)
    h = a[a.contrast == 'H4 vs L4']; put('h4l4_all_max', f'{h.gain_pct.abs().max():.1f}', src); put('h4l4_n', len(h), src)
    b = a[(a.dataset == 'bdg2017') & a.contrast.isin(['E3 vs L', 'E4 vs L', 'H4 vs L', 'L4 vs L'])]; assert (b.lo > 0).all() and len(b) == 24
    f = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_family9.csv'); f = f[['dataset', 'weather', 'contrast', 'gain_pct', 'lo', 'hi', 'signflip_p']]
    p = pd.read_csv(REV / 'T1A_unseen/scores/T1A_contrasts.csv')
    p = p[(((p.code == 'C22') & (p.endpoint == 'January')) | ((p.code != 'C22') & (p.endpoint == 'four-origin'))) & p.cluster.isin(['building_id', 'site_id'])].copy()
    p['weather'] = p.weather.map({'observed_weather': 'observed', 'exante_weather': 'exante', 'past_weather_proxy': 'proxy'})
    q = pd.concat([f, p.rename(columns={'code': 'dataset'})[f.columns]], ignore_index=True); src = 'T1B_scenario/outputs/retro_all_family9.csv; T1A_unseen/scores/T1A_contrasts.csv'
    for m in ['E4', 'L4', 'HA14']:
        for sc, w in [('observed', 'obs'), ('exante', 'xan'), ('proxy', 'prx')]:
            g = q[(q.contrast == f'{m} vs L') & (q.weather == sc)]; assert len(g) == 5, (m, sc, len(g))
            put(f'five_{m}_{w}_min', num(g.gain_pct.min()), src); put(f'five_{m}_{w}_max', num(g.gain_pct.max()), src); put(f'five_{m}_{w}_nsig', int((g.lo > 0).sum()), src)
            put(f'five_{m}_{w}_npos', int((g.gain_pct > 0).sum()), src)
        g = q[q.contrast == f'{m} vs L']; put(f'five_{m}_all_pos', int((g.gain_pct > 0).sum()), src); put(f'five_{m}_all_n', len(g), src)
    h = p[(p.contrast == 'H4 vs L4')]; put('p_h4l4_max', f'{h.gain_pct.abs().max():.1f}', 'T1A_unseen/scores/T1A_contrasts.csv')


def main():
    derived_text_values()
    deep_models()
    development_rules()
    rule_choice()
    prospective()
    t1a_times()
    retro_all()
    towt_windows()
    guard()
    ratio_calibration()
    data_facts()
    weather_quality()
    capacity_search()
    paired_ab()
    seed_variation()
    cost()
    exposure()
    out = HERE / 'build'; out.mkdir(exist_ok=True)
    lines = ['% written by make_values.py; do not edit', '\\makeatletter']
    for k, (text, _) in sorted(V.items()):
        lines.append('\\expandafter\\def\\csname val@' + k + '\\endcsname{' + text + '}')
    lines.append('\\makeatother')
    (out / 'values.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    with (out / 'values_sources.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(['key', 'value', 'source'])
        for k, (text, src) in sorted(V.items()):
            w.writerow([k, text, src])
    print(f'{len(V)} values written')


if __name__ == '__main__':
    main()
