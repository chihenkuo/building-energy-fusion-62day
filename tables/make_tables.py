r"""Write the LaTeX bodies of the new tables of the revised manuscript into build/tables/ from the result files of
the revision.  No number is typed here.  A table whose source file does not exist yet is written as a red note.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REV = HERE.parent
OUT = HERE / 'build' / 'tables'
MINUS = '$-$'


def num(x, d=1):
    s = f'{abs(x):.{d}f}'
    return (MINUS if x < 0 and float(s) != 0 else '') + s


def interval(g, lo, hi, d=1):
    return f'{num(g, d)} ({num(lo, d)}, {num(hi, d)})'


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text + '\n', encoding='utf-8', newline='\n')


def pending(name, what):
    write(name, '\\tbd{' + what + '}')


def contrasts():
    """Paired contrasts of the temporal validation under the weather settings (experiments A and B; ex-ante when present)."""
    p = REV / 'outputs/A_B_paired_intervals.csv'
    if not p.exists():
        return pending('tab_contrasts.tex', 'paired contrasts')
    a = pd.read_csv(p)
    x = REV / 'T1B_scenario/outputs/exante_retro_ab_family.csv'          # written after the GPU run of scenario X
    if x.exists():
        a = pd.concat([a, pd.read_csv(x)], ignore_index=True)
    settings = [s for s in ['observed', 'exante', 'proxy'] if s in set(a.weather)]
    head = {'observed': 'Observed weather', 'exante': 'Ex-ante weather', 'proxy': 'Proxy weather'}
    order = ['E3 vs L', 'E4 vs L', 'H4 vs L', 'L4 vs L', 'H4 vs L4']
    lines = ['\\begin{tabular}{@{}ll' + 'c' * len(settings) + '@{}}', '\\toprule',
             'Endpoint & Contrast & ' + ' & '.join(head[s] for s in settings) + '\\\\']
    for ds, title in [('bdg2017', 'BDG2 2017 (16 sites)'), ('cofactor2021', 'COFACTOR 2021 (45 buildings)')]:
        lines += ['\\midrule', '\\multicolumn{' + str(2 + len(settings)) + '}{@{}l}{\\textit{' + title + '}}\\\\']
        for end, label in [('January', 'January'), ('four-origin', 'Four origins')]:
            for k, c in enumerate(order):
                cells = []
                for s in settings:
                    r = a[(a.weather == s) & (a.dataset == ds) & (a.endpoint == end) & (a.contrast == c)]
                    assert len(r) == 1, (s, ds, end, c, len(r))
                    r = r.iloc[0]; cells.append(interval(r.gain_pct, r.lo, r.hi))
                lines.append((label if k == 0 else '') + ' & ' + c.replace(' vs ', ' vs.\\ ') + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_contrasts.tex', '\n'.join(lines))


def seeds():
    p = REV / 'F_multiseed/outputs/seed_summary.csv'
    if not p.exists():
        return pending('tab_seeds.tex', 'seed variation')
    s = pd.read_csv(p); s = s[s.scenario == 'observed']
    lines = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
             ' & \\multicolumn{2}{c}{RMSLE, mean $\\pm$ s.d.\\ over three seeds} & \\multicolumn{2}{c}{Gain over L of the same seed (\\%)}\\\\',
             '\\cmidrule(lr){2-3}\\cmidrule(l){4-5}', 'Method & January & Four origins & January & Four origins\\\\', '\\midrule']
    names = {'L': 'L', 'H': 'H', 'L+S': '$\\tfrac12$L $+\\tfrac12$S', 'E3': 'E3', 'E4': 'E4', 'H4': 'H4', 'L4': 'L4', 'HA14': 'HA14'}
    for m, label in names.items():
        j = s[(s.model == m) & (s.endpoint == 'January')].iloc[0]; f = s[(s.model == m) & (s.endpoint == 'four_origin')].iloc[0]
        gain = (lambda r: '--' if m == 'L' else f'{num(r.gain_vs_L_mean, 2)} $\\pm$ {r.gain_vs_L_sd:.2f}')
        lines.append(f'{label} & {j["mean"]:.4f} $\\pm$ {j.sd:.4f} & {f["mean"]:.4f} $\\pm$ {f.sd:.4f} & {gain(j)} & {gain(f)}\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_seeds.tex', '\n'.join(lines))


def cost():
    p = REV / 'T2_5_7_hyperparams_costs/cost_table_observed.csv'
    if not p.exists():
        return pending('tab_cost.tex', 'cost')
    c = pd.read_csv(p)
    towt = {}
    for ds, name in [('bdg2017', 'BDG2 2017'), ('cofactor2021', 'COFACTOR 2021')]:
        secs = [json.loads(f.read_text(encoding='utf-8'))['seconds'] for f in sorted((REV / 'T1C_towt/forecasts' / ds).glob('*/observed_weather_W.json'))]
        assert len(secs) == 4, (ds, len(secs))
        towt[name] = sum(secs) / 4
    lines = ['\\begin{tabular}{@{}lccccccc@{}}', '\\toprule',
             ' & \\multicolumn{5}{c}{Experts} & \\multicolumn{2}{c}{Fusions}\\\\', '\\cmidrule(lr){2-6}\\cmidrule(l){7-8}',
             'Dataset & L & H & C & T & W & E3 & E4\\\\', '\\midrule']
    for name, streams in [('BDG2 2017', '2,380 meters'), ('COFACTOR 2021', '45 buildings')]:
        g = c[c.dataset == name]; assert len(g) == 4
        m = g[['L', 'H', 'C', 'T']].mean(); e3 = m.L + m.C; e4 = m.L + m.C + m['T']
        f = lambda v: f'{v / 60:.1f}'
        lines.append(f'{name} ({streams}) & {f(m.L)} & {f(m.H)} & {f(m.C)} & {f(m["T"])} & {f(towt[name])} & {f(e3)} & {f(e4)}\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_cost.tex', '\n'.join(lines))


def exposure():
    p = REV / 'outputs/I_rmsle_by_stratum.csv'; q = REV / 'outputs/I_contrasts_by_stratum.csv'
    if not (p.exists() and q.exists()):
        return pending('tab_exposure.tex', 'pretraining exposure')
    r = pd.read_csv(p); c = pd.read_csv(q)
    r = r[(r.weather == 'observed') & (r.endpoint == 'four-origin')]; c = c[(c.weather == 'observed') & (c.endpoint == 'four-origin')]
    strata = [('bdg2017', 'documented_elec', 'Electricity, documented sites'), ('bdg2017', 'other_elec', 'Electricity, other sites'),
              ('bdg2017', 'thermal', 'Thermal meters'), ('cofactor2021', 'cofactor', 'COFACTOR 2021')]
    lines = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
             ' & \\multicolumn{3}{c}{RMSLE} & \\multicolumn{3}{c}{Gain (\\%) with interval}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}',
             'Stratum & S & C & T & C vs.\\ S & T vs.\\ S & E4 vs.\\ E3\\\\', '\\midrule']
    for ds, st, label in strata:
        a = r[(r.dataset == ds) & (r.stratum == st)]; assert len(a) == 1, (ds, st, len(a)); a = a.iloc[0]
        cells = []
        for con in ['C vs S', 'T vs S', 'E4 vs E3']:
            b = c[(c.dataset == ds) & (c.stratum == st) & (c.contrast == con)]; assert len(b) == 1, (ds, st, con, len(b)); b = b.iloc[0]
            cells.append(interval(b.gain_pct, b.lo, b.hi) if pd.notna(b.lo) else num(b.gain_pct))
        lines.append(f'{label} & {a.S:.3f} & {a.C:.3f} & {a["T"]:.3f} & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_exposure.tex', '\n'.join(lines))


def energy():
    """Energy totals in the temporal validation: portfolio bias and share of streams within 10% NMBE (observed weather)."""
    p = REV / 'T1B_scenario/outputs/retro_all_energy.csv'; q = REV / 'T1B_scenario/outputs/retro_all_rmsle.csv'
    if not (p.exists() and q.exists()):
        return pending('tab_energy.tex', 'energy totals')
    e = pd.read_csv(p).set_index(['scenario', 'group', 'model']); r = pd.read_csv(q).set_index(['dataset', 'scenario', 'model'])
    models = [('L', 'L'), ('E4', 'E4'), ('E5g', 'E5g'), ('E3w', 'E3w'), ('W', 'W')]
    groups = [('BDG2 electricity', 'BDG2 electricity'), ('BDG2 steam', 'BDG2 steam'), ('BDG2 chilled water', 'BDG2 chilled water'),
              ('BDG2 hot water', 'BDG2 hot water'), ('COFACTOR', 'COFACTOR 2021')]
    n = len(models)
    lines = ['\\begin{tabular}{@{}l' + 'c' * (2 * n) + '@{}}', '\\toprule',
             ' & \\multicolumn{' + str(n) + '}{c}{Bias of the total (\\%)} & \\multicolumn{' + str(n) + '}{c}{Streams with $|$NMBE$|\\le 10\\%$ (\\%)}\\\\',
             f'\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(l){{{n + 2}-{2 * n + 1}}}',
             'Group & ' + ' & '.join(lab for _, lab in models) + ' & ' + ' & '.join(lab for _, lab in models) + '\\\\', '\\midrule']
    for g, label in groups:
        bias = [num(e.loc[('observed', g, m), 'bias']) for m, _ in models]
        share = [f'{e.loc[("observed", g, m), "within10"]:.1f}' for m, _ in models]
        lines.append(label + ' & ' + ' & '.join(bias) + ' & ' + ' & '.join(share) + '\\\\')
    lines += ['\\midrule', ' & \\multicolumn{' + str(n) + '}{c}{RMSLE, BDG2 2017} & \\multicolumn{' + str(n) + '}{c}{RMSLE, COFACTOR 2021}\\\\',
              f'\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(l){{{n + 2}-{2 * n + 1}}}']
    row = [f'{r.loc[("bdg2017", "observed", m), "four_origin"]:.3f}' for m, _ in models] + [f'{r.loc[("cofactor2021", "observed", m), "four_origin"]:.3f}' for m, _ in models]
    lines.append('Four-origin mean & ' + ' & '.join(row) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_energy.tex', '\n'.join(lines))


def prospective():
    """T1-A: RMSLE of the main methods and the nine registered contrasts, primary end point of each data set."""
    S = REV / 'T1A_unseen/scores'
    if not (S / 'T1A_contrasts.csv').exists():
        return pending('tab_prospective.tex', 'prospective validation')
    c = pd.read_csv(S / 'T1A_contrasts.csv'); rm = pd.read_csv(S / 'T1A_rmsle.csv')
    prim = {'C22': 'January', 'OSL': 'four-origin', 'BNC': 'four-origin'}
    clus = {'C22': 'building_id', 'OSL': 'building_id', 'BNC': 'site_id'}
    codes = ['C22', 'OSL', 'BNC']
    settings = [('observed_weather', 'Observed weather'), ('exante_weather', 'Ex-ante weather')]
    methods = ['L', 'S', 'C', 'T', 'L+S', 'E4', 'L4', 'HA14', 'W', 'E5n']
    order = ['E4 vs L', 'E3 vs L', 'L+S vs L', 'L4 vs L', 'HA14 vs L', 'HA14 vs E4', 'HA14 vs L4', 'H4 vs L4', 'E4 vs L+S']
    lines = ['\\begin{tabular}{@{}l' + 'c' * len(codes) + '@{}}', '\\toprule',
             ' & COFACTOR 2022 & Oslo schools & BDG2 outside GEPIII\\\\', ' & (January) & (four origins) & (four origins)\\\\']
    for w, title in settings:
        lines += ['\\midrule', '\\multicolumn{4}{@{}l}{\\textit{' + title + ': RMSLE}}\\\\']
        for m in methods:
            cells = []
            for code in codes:
                r = rm[(rm.code == code) & (rm.weather == w) & (rm.endpoint == prim[code])]
                assert len(r) == 1; cells.append(f'{r.iloc[0][m]:.3f}')
            lines.append(nice(m) + ' & ' + ' & '.join(cells) + '\\\\')
        lines += ['\\multicolumn{4}{@{}l}{\\textit{' + title + ': gain of the first method, \\% (interval)}}\\\\']
        for k in order:
            cells = []
            for code in codes:
                r = c[(c.code == code) & (c.weather == w) & (c.endpoint == prim[code]) & (c.cluster == clus[code]) & (c.contrast == k)]
                assert len(r) == 1, (code, w, k, len(r)); r = r.iloc[0]
                cells.append(interval(r.gain_pct, r.lo, r.hi))
            lines.append(pair(k) + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_prospective.tex', '\n'.join(lines))



PM = ' $\\pm$ '
HALF = '$\\tfrac12$L $+\\tfrac12$S'
DEEP = REV / 'T2_4_deep_models/scores/20261223_130640/summary'


def nice(m):
    return HALF if m == 'L+S' else m


def pair(c):
    a, b = c.split(' vs '); return nice(a) + ' vs.\\ ' + nice(b)


def deep_models():
    """Table of the 16 trainable families with three seeds."""
    s = pd.read_csv(DEEP / 'seeds_default.csv'); f = pd.read_csv(REV / 'T2_4_deep_models/lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv').set_index(['dataset', 'tree', 'model'])
    name = {'TimeMAE_scratch400': 'TimeMAE (from scratch)', 'AutoTimes_GPT2': 'AutoTimes (GPT-2)', 'xLSTM_mLSTM': 'xLSTM'}
    a = s[s.dataset == 'main'].set_index('family'); b = s[s.dataset == 'external'].set_index('family'); assert len(a) == len(b) == 16
    lines = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule', ' & \\multicolumn{2}{c}{ASHRAE} & \\multicolumn{2}{c}{CU-BEMS}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(l){4-5}',
             'Model & RMSLE & Gain over L (\\%) & RMSLE & Gain over L (\\%)\\\\', '\\midrule']
    l1, l2 = f.loc[('main', 'L0', 'L')], f.loc[('external', 'L0', 'L')]
    lines += [f'LightGBM (L) & {l1["mean"]:.4f}{PM}{l1.sd:.4f} & -- & {l2["mean"]:.4f}{PM}{l2.sd:.4f} & --\\\\', '\\midrule']
    for k in a.sort_values('mean').index:
        lines.append(f'{name.get(k, k)} & {a.loc[k, "mean"]:.4f}{PM}{a.loc[k, "sd"]:.4f} & {num(a.loc[k, "gain_pct"])} & {b.loc[k, "mean"]:.4f}{PM}{b.loc[k, "sd"]:.4f} & {num(b.loc[k, "gain_pct"])}\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_deep.tex', '\n'.join(lines))


def budget():
    """Equal tuning budget: original and selected configuration (three seeds) and the fusions with both trees."""
    h = pd.read_csv(DEEP / 'hpo_only.csv').set_index(['dataset', 'family']); f = pd.read_csv(REV / 'T2_4_deep_models/lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv').set_index(['dataset', 'tree', 'model'])
    lines = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule', ' & \\multicolumn{3}{c}{ASHRAE} & \\multicolumn{3}{c}{CU-BEMS}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}',
             'Model & Original & Selected & Change (\\%) & Original & Selected & Change (\\%)\\\\', '\\midrule']
    ms = lambda m, s: f'{m:.4f}{PM}{s:.4f}'
    for k, label in [('LightGBM', 'LightGBM (L)'), ('xLSTM_mLSTM', 'xLSTM'), ('LSTM', 'LSTM'), ('TSMixer', 'TSMixer'), ('PatchTST', 'PatchTST')]:
        cells = []
        for ds in ['main', 'external']:
            r = h.loc[(ds, k)]; cells += [ms(r.default_mean, r.default_sd), ms(r.tuned_mean, r.tuned_sd), num(r.change_pct)]
        lines.append(label + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\midrule', '\\multicolumn{7}{@{}l}{\\textit{Fixed fusions with the original and with the selected LightGBM}}\\\\']
    for m in ['L+S', 'E3', 'E4', 'L4']:
        cells = []
        for ds in ['main', 'external']:
            a, b = f.loc[(ds, 'L0', m)], f.loc[(ds, 'tuned', m)]; cells += [ms(a['mean'], a.sd), ms(b['mean'], b.sd), num(100 * (b['mean'] / a['mean'] - 1))]
        lines.append(nice(m) + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_budget.tex', '\n'.join(lines))


def grid():
    """Appendix: every configuration of the equal-budget grid at the selection seed, with the number of selections."""
    c = pd.read_csv(DEEP / 'all_configs.csv').set_index(['dataset', 'family']); n = pd.read_csv(DEEP / 'selection_counts.csv').set_index(['dataset', 'family'])
    L = REV / 'T2_4_deep_models/lgb_grid/scores/20261221_102751'
    lc = pd.read_csv(L / 'scores_all_configs_seed20261009.csv').set_index(['dataset', 'config']).equal_origin_rmsle; ln = pd.read_csv(L / 'selection_counts.csv').set_index(['dataset', 'config']).jobs_selected
    spec = {'c0': '$10^{-3}$, 64, 200', 'c1': '$3\\times10^{-4}$, 64, 200', 'c2': '$10^{-3}$, 128, 200', 'c3': '$3\\times10^{-4}$, 128, 200',
            'c4': '$10^{-3}$, 64, 1,000', 'c5': '$3\\times10^{-4}$, 64, 1,000', 'c6': '$10^{-3}$, 128, 1,000', 'c7': '$3\\times10^{-4}$, 128, 1,000'}
    lspec = {'L0': '127, 0.05, 80, 0.9/0.8', 'L1': '255, 0.05, 80, 0.7/0.7', 'L2': '127, 0.02, 80, 0.7/0.7', 'L3': '255, 0.02, 80, 0.9/0.8',
             'L4': '127, 0.05, 20, 0.7/0.7', 'L5': '255, 0.05, 20, 0.9/0.8', 'L6': '127, 0.02, 20, 0.9/0.8', 'L7': '255, 0.02, 20, 0.7/0.7'}
    spec_json = json.loads((REV / 'T2_4_deep_models/tuning_grid.json').read_text(encoding='utf-8')); assert spec_json                      # definitions: TUNING_PROPOSAL.md, sections 3 and 4
    fam = ['LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST']
    lines = ['\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule', ' & \\multicolumn{4}{c}{ASHRAE} & \\multicolumn{4}{c}{CU-BEMS}\\\\', '\\cmidrule(lr){2-5}\\cmidrule(l){6-9}',
             'Configuration & ' + ' & '.join(['LSTM & TSMixer & xLSTM & PatchTST'] * 2) + '\\\\', '\\midrule']
    for k in spec:
        cells = [f'{c.loc[(ds, m), k]:.3f} ({n.loc[(ds, m), k]})' for ds in ['main', 'external'] for m in fam]
        lines.append(spec[k] + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\midrule', ' & \\multicolumn{4}{c}{LightGBM, ASHRAE} & \\multicolumn{4}{c}{LightGBM, CU-BEMS}\\\\', '\\midrule']
    for k in lspec:
        lines.append(lspec[k] + ' & ' + ' & '.join('\\multicolumn{4}{c}{' + f'{lc[(ds, k)]:.4f} ({ln[(ds, k)]})' + '}' for ds in ['main', 'external']) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_grid.tex', '\n'.join(lines))


def temporal():
    """Table of the temporal validation: the six frozen methods, L4 and HA14 (post hoc) and the ex-ante setting."""
    r = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_rmsle.csv').set_index(['dataset', 'scenario', 'model'])
    g = pd.read_csv(REV / 'J_rule_choice/outputs/g14_bdg2017.csv').set_index('model').observed
    e = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_energy.csv').set_index(['scenario', 'group', 'model']).g14
    models = ['H4', 'E4', 'E3', 'L', 'H', 'L+S', 'L4', 'HA14']; label = {'L': 'LightGBM (L)', 'H': 'Hurdle (H)'}
    val = {}
    for m in models:
        for ds in ['bdg2017', 'cofactor2021']:
            val[(m, ds)] = [r.loc[(ds, 'observed', m), 'January'], r.loc[(ds, 'observed', m), 'four_origin'], r.loc[(ds, 'exante', m), 'four_origin'], r.loc[(ds, 'proxy', m), 'four_origin'],
                            g[m] if ds == 'bdg2017' else e[('observed', 'COFACTOR', m)]]
    best = {(ds, j): (max if j == 4 else min)(val[(m, ds)][j] for m in models) for ds in ['bdg2017', 'cofactor2021'] for j in range(5)}
    lines = ['\\begin{tabular}{@{}lccccc@{\\hspace{0.25cm}}ccccc@{}}', '\\toprule', ' & \\multicolumn{5}{c}{BDG2 2017 (2,380 meters)} & \\multicolumn{5}{c}{COFACTOR 2021 (45 buildings)}\\\\',
             '\\cmidrule(lr){2-6}\\cmidrule(l){7-11}', 'Method & Jan & 4-origin & \\rev{Ex-ante} & Proxy & G14 & Jan & 4-origin & \\rev{Ex-ante} & Proxy & G14\\\\', '\\midrule']
    for m in models:
        cells = []
        for ds in ['bdg2017', 'cofactor2021']:
            for j, v in enumerate(val[(m, ds)]):
                t = f'{v:.1f}' if j == 4 else f'{v:.3f}'
                if t == (f'{best[(ds, j)]:.1f}' if j == 4 else f'{best[(ds, j)]:.3f}'):
                    t = '\\textbf{' + t + '}'
                cells.append('\\rev{' + t + '}' if j == 2 or m in ('L4', 'HA14') else t)
        first = label.get(m, nice(m)); first = '\\rev{' + first + '}' if m in ('L4', 'HA14') else first
        if m == 'L4':
            lines.append('\\midrule')
        lines.append(first + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    write('tab_indep.tex', '\n'.join(lines))


def main():
    for f in (contrasts, seeds, cost, exposure, energy, prospective, deep_models, budget, grid, temporal):
        f()
    print('tables written:', sorted(p.name for p in OUT.glob('*.tex')))


if __name__ == '__main__':
    main()
