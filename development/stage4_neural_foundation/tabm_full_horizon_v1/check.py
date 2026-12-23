from protocol import *
import ast,numpy as np,pandas as pd
from score import paired_bootstrap
for file in H.glob('*.py'):ast.parse(file.read_text(encoding='utf8'))
scales=dict(zip(ARMS,[1,4,.25,9,16,.49,.81]));rows=[]
for a,scale in scales.items():
    for site,n,error in [(0,13,1),(1,117,50),(2,29,7),(3,5,19)]:
        rows.append({'arm':a,'site_id':site,'n':n,'sse':scale*error})
result=paired_bootstrap(pd.DataFrame(rows))
for row in result.to_dict('records'):
    expected=100*(1-np.sqrt(scales[row['arm']]))
    for key in ['point_gain_pct','lower95_pct','upper95_pct']:np.testing.assert_allclose(row[key],expected,atol=1e-12)
need((pd.Timestamp(END)-pd.Timestamp(START)).days==62,'Wrong full horizon')
write(H/'checks.json',{'status':'PASS_SYNTAX_7_ARMS_ANALYTIC_SITE_BOOTSTRAP_AND_62_DAY_WINDOW','checks':'Four unequal site counts with exactly known error ratios; observed pooled gain and both quantiles recover analytic ratios for seven arms. Real feature and checkpoint parity must pass during execution.','project_fits':0,'project_targets_read':False})
print('PASS_SYNTAX_7_ARMS_ANALYTIC_SITE_BOOTSTRAP_AND_62_DAY_WINDOW')
