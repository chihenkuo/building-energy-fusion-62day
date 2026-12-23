import datetime,py_compile
from pathlib import Path
from models import *
from panel import read,write,verify
parent=ROOT.parent/'timexl_numeric_v1';release=parent/'release_v1.json'
need(sha(release)=='6f35985459aa8db8143c56688e37add29fb1acecaa80ad74bbcafc9a09f4a72d','Changed original release')
original=read(release);verify(original['pins'])
for name,status in [('backend_checks.json','PASS_TWO_NUMERIC_COMPONENTS_FULL_HORIZON_TRAIN_RELOAD'),('floor_checks.json','PASS_BOTH_FLOORED_MODELS_PRIOR_STATISTICS_AND_MASK_CONTRACT')]:
    checks=read(ROOT/name);need(checks['status']==status,'Missing checks');verify(checks['source_pins'])
verify(read(ROOT/'derivation.json')['parent_pins'])
for name in ['sequence_job_cpu.py','score_main.py','score_external.py','run.py']:
    need(sha(ROOT/name)==sha(parent/name),'Changed runner/boundary/scorer')
audit=ROOT.parent/'timexl_scaling_audit_v1'
need(read(audit/'multichannel_replay.json')['tiny_scale_windows']==30,'Missing actual multichannel diagnosis')
paths=list(ROOT.glob('*.py'))+[ROOT/'backend_checks.json',ROOT/'floor_checks.json',ROOT/'derivation.json',
    ROOT.parent/'conditioning_v1/conditioning.py',audit/'summary.json',audit/'multichannel_replay.json',release]
pins=dict(original['pins'])
for p in paths:
    if p.suffix=='.py':py_compile.compile(str(p),doraise=True)
    pins[str(p.resolve())]=sha(p)
verify(pins)
write(ROOT/'release_v1.json',{**original,'status':'FROZEN48_PAIRED_TARGET_FLOOR_NUMERICAL_JOBS',
    'created_at':datetime.datetime.now().astimezone().isoformat(),'pins':pins,'target_standard_deviation_floor':.1,
    'selector_budget_steps':200,'original_release_sha256':sha(release),
    'recipe':original['recipe']+' Both arms use an existing target scale floor0.1, restored by constructor at reload; covariate normalization and missing-input handling unchanged.',
    'motivation':'Prior-only candidate-window audit and exact BaseModel multichannel replay show near-constant histories can acquire tiny nonzero scales; test matched conditioning effect.',
    'objective_note':'Clamping target scale also changes relative training-window weights in normalized MSE. No claim of pure roundoff correction.',
    'evaluation':'All48 forecasts before independent score. Compare both floored architectures with their saved200step native counterparts; no final test or automatic promotion.',
    'novelty_claim':False,'primary_promoted':False,'final_test_read':False})
print('FROZEN',sha(ROOT/'release_v1.json'),flush=True)
