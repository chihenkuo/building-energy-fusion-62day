import sys,datetime,py_compile,inspect
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from models import FAMILIES
need(not (ROOT/'release_v1.json').exists(),'Already frozen')
checks=read(ROOT/'backend_checks_v1.json');verify(checks['source_pins'])
need(checks['status']=='PASS_FOUR_ARMS_FULL_HORIZON_TRAIN_SAVE_RELOAD' and [x['family'] for x in checks['results']]==FAMILIES,'Incomplete checks')
main=read(HERE/'release_v2.json');external=read(HERE/'external_v1/release_v1.json')
pins={**main['pins'],**external['pins']}
paths=list(ROOT.rglob('*.py'))+[ROOT/'vendor_provenance.json',ROOT/'backend_checks_v1.json',HERE/'release_v2.json',HERE/'external_v1/release_v1.json',HERE/'tslib_expansion_v1/release_v1.json']
from neuralforecast.common._base_model import BaseModel
import neuralforecast.core as nf_core
paths += [Path(inspect.getfile(BaseModel)),Path(nf_core.__file__)]
for p in paths:
    pins[str(p.resolve())]=sha(p)
    if p.suffix=='.py':py_compile.compile(str(p),doraise=True)
jobs=[]
for dataset,origins,meters in [('main',['2016-07-01','2016-06-01','2016-08-01'],range(4)),('external',['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],range(3))]:
    for origin in origins:
        for family in FAMILIES:
            for meter in meters:jobs.append(dict(dataset=dataset,origin=origin,family=family,meter=meter))
need(len(jobs)==96,'Wrong roster');verify(pins)
write(ROOT/'release_v1.json',{'status':'FROZEN96_CONVTIMENET_TIMEMAE_JOBS','pins':pins,
 'package_versions':main['package_versions'],'created_at':datetime.datetime.now().astimezone().isoformat(),
 'families':FAMILIES,'jobs':jobs,'wall_seconds_per_job':5400,
 'supervised_fits_planned':192,'additional_SSL_fits_planned':48,
 'context_hours':CONTEXT,'horizon_hours':HORIZON,'random_seed':20261009,
 'architectures':{'ConvTimeNet':'Author channel-independent forecast network; energy only;6layers width64; deformable patches24 stride12; kernels9,11,15,21,29,39',
 'TimeMAE':'Author encoder8layers width64,4heads,patch24.11joint historical variables. Original num_class head repurposed to1488 energy outputs. Finetune all student layers. Independent EMA teacher fixes original shared-storage copy.'},
 'budgets':{'ConvTimeNet':200,'TimeMAE_scratch':200,'TimeMAE_SSL':'200SSL + up to200supervised','TimeMAE_scratch400':400},
 'SSL':'5MRR+MCC with label smoothing0.2, masking0.6, EMA0.99, AdamW LR0.001. Only complete672hour past windows; selector excludes preceding1488hour validation block; refit uses past only.',
 'control':'400-step supervised arm controls total update budget approximately, not equal wall time or FLOPs. Early stopping may reduce actual updates; report actual steps/times.',
 'future_covariates':{k:[] for k in FAMILIES},'selection':'Same preceding62day validation, full outer1488hour masked MSE, no outer-outcome selection.',
 'evaluation':'All96 forecasts and project checkpoint replays before scoring. Identical eligibility and fixed LGB127 fallback. No final-test access.',
 'status_boundary':'CPU synthetic full-horizon checks only; no project model accuracy yet.',
 'novelty_claim':False,'primary_promoted':False,'final_test_read':False})
print(sha(ROOT/'release_v1.json'),len(jobs),flush=True)
