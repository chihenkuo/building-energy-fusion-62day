import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'T1A_unseen'))
import summarize_t1a as st
g = pd.read_csv(HERE.parent / 'outputs/grouped_errors_r1.csv').rename(columns={'model': 'method'})
g['method'] = g.method.map({'equal4': 'E4', 'direct_lgb127': 'L', 'half_hurdle_equal4': 'H4', 'equal3_chronos': 'E3', 'half_lgb_equal4': 'L4',
                            'ordinary_hurdle': 'H', 'half_lgb_weekly': 'L+S'})
C = [('E4', 'L'), ('E3', 'L'), ('H4', 'L'), ('L4', 'L'), ('H4', 'L4')]; rows = []
for scen in ['observed', 'proxy']:
    for ds, yr, cl in [('bdg2017', '2017', 'site_id'), ('cofactor2021', '2021', 'building_id')]:
        gg = g[(g.scenario == scen) & (g.dataset == ds)]
        for scope, oo in [('January', [f'{yr}-01-01']), ('four-origin', [f'{yr}-{m}-01' for m in ('01', '04', '07', '10')])]:
            for cand, ctrl in C:
                r = st.paired(gg, cl, cand, ctrl, oo, family=len(C)); rows.append(dict(weather=scen, dataset=ds, endpoint=scope, **r))
t = pd.DataFrame(rows); t.to_csv(HERE / 'signflip_and_bootstrap.csv', index=False)
pd.set_option('display.width', 220); print(t.round(4).to_string())
