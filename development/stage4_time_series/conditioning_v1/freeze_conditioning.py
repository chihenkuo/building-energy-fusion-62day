import sys,datetime,py_compile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from conditioning import ARMS
WORK=Path(__file__).resolve().parent
need(not (WORK/'release_v1.json').exists(),'Release exists; do not overwrite')
source=(HERE/'score_sequence_family.py').read_text(encoding='utf-8')
source=source.replace('from panel import *',"import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent))\nfrom panel import *\nWORK=Path(__file__).resolve().parent")
source=source.replace('def score(family,origin,dest):','def score(family,origin,dest,arm):\n    release_condition=read(WORK/\'release_v1.json\');verify(release_condition[\'pins\'])')
source=source.replace("out=HERE/'runs/run_v2'/f'{origin}_{family}_meter{meter}'", "out=WORK/'runs/run_v1'/arm/f'{origin}_{family}_meter{meter}'")
source=source.replace("verify(r['artifact_pins']);p=out/", "need(r['details']['conditioning']['arm']==arm and r['details']['checkpoint_reload_prediction_verified'],'Wrong conditioning recipe or unverified checkpoint');verify(r['artifact_pins']);p=out/")
source=source.replace("'family':family,'origin':origin,'metrics':metrics", "'family':family,'origin':origin,'conditioning_arm':arm,'conditioning_release_sha256':sha(WORK/'release_v1.json'),'metrics':metrics")
source=source.replace("x=a.parse_args();score(x.family,x.origin,x.output)", "a.add_argument('--arm',choices=['mask_fill','target_floor','mask_fill_target_floor'],required=True);x=a.parse_args();score(x.family,x.origin,x.output,x.arm)")
(WORK/'score_conditioning.py').write_text(source,encoding='utf-8')
for p in WORK.glob('*.py'):py_compile.compile(str(p),doraise=True)
checks=read(WORK/'checks_v1.json');need(checks['status']=='PASS_CONDITIONING_CONTRACT_AND_CHECKPOINT_RECIPE','Checks failed')
old=read(HERE/'release_v2.json');pins=dict(old['pins'])
for p in list(WORK.glob('*.py'))+[WORK/'checks_v1.json',HERE/'release_v2.json',HERE/'prior_scaling_diagnostics_v1/summary.json']:
    pins[str(p.resolve())]=sha(p)
jobs=[{'arm':arm,'origin':origin,'family':family,'meter':meter}
      for origin in ['2016-07-01','2016-06-01','2016-08-01']
      for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']
      for arm in ARMS[1:] for meter in range(4)]
write(WORK/'release_v1.json',{'status':'FROZEN_216_CONDITIONING_ABLATION_JOBS','created_at':datetime.datetime.now().astimezone().isoformat(),
    'pins':pins,'package_versions':old['package_versions'],'jobs':jobs,'wall_seconds_per_job':5400,
    'paired_control':'Existing72 native normalization neural jobs from immutable main release_v2; same recipes, seed, selector/refit and full1488h horizon.',
    'design':'2x2 target std floor0.1 x historical mean fill of unavailable inputs; baseline plus3 new arms. Exogenous scaling unchanged. No hyperparameter search.',
    'reason':'Prior-only16384window diagnostic showed near-zero scales and extreme missing placeholders; observed July development scores also motivated audit.',
    'analysis_commitment':'Report all arms and origins, by-meter and zero/positive/horizon errors; do not select by only July or claim conditioning itself is novel.',
    'final_test_read':False,'external_replication':'Only after implementation checks and main ablation; not included in216jobs.'})
print(sha(WORK/'release_v1.json'),len(jobs),flush=True)
