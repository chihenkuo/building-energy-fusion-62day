import datetime,py_compile
from common import *
need(not (HERE/'release_v1.json').exists(),'Release already exists')
need(read(HERE/'flow_checks.json')['status']=='PASS_TWO_ORIGIN_MOCK_CONTROL_FLOW','Flow checks incomplete')
binding=HERE.parent/'local_calendar_temperature/release_v1.json'
need(sha(binding)=='3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d','Changed reference binding')
source=read(binding);entries=[];pins={}
for e in source['prepared']:
    if e['origin'] not in ORIGINS:continue
    path=Path(e['path']);m=read(path);need(m['origin']==e['origin'] and not m['outer_targets_stored'],'Wrong prepared manifest')
    need(sha(path)==source['input_sha256'][str(path.resolve())],'Changed prepared manifest')
    entries.append({'origin':e['origin'],'path':str(path.resolve()),'sha256':sha(path)})
    pins[str(path.resolve())]=sha(path)
    for a in m['artifacts']:storage.verify_artifact(path.parent,a)
    pins.update(m['source_sha256'])
need({e['origin'] for e in entries}==set(ORIGINS),'Missing origins')
for p in HERE.glob('*.py'):py_compile.compile(str(p),doraise=True)
paths=list(HERE.glob('*.py'))+[HERE/'flow_checks.json',OLD/'estimator.py',OLD/'score_control.py',OLD/'scoring_v1/scoring_receipt.json',OLD/'runs/run_v1/completion.json',binding,
    FORWARD/'root_execution_binding_v1.json',HERE.parent/'capacity_search/protocol.json',HERE.parent/'capacity_search_output_audit/audit_v1/audit.json',HERE.parent/'forward_validation_scoring/score_forward.py']
for p in paths:pins[str(p.resolve())]=sha(p)
references=[r for r in source['references'] if r['origin'] in ORIGINS]
need(len(references)==8,'Expected8 matched reference predictions')
score_pins={r['path']:r['sha256'] for r in references}
for name in ['train_month01_06.parquet','dev_month07_08.parquet','select_month09_10.parquet']:
    path=str((RESEARCH/'data_cache'/name).resolve());score_pins[path]=source['input_sha256'][path]
verify(pins);verify(score_pins)
write(HERE/'release_v1.json',{'status':'FROZEN_UNCHANGED_HURDLE32FIT_TWO_ORIGIN_REPLICATION','created_at':datetime.datetime.now().astimezone().isoformat(),
    'source_pins':pins,'score_input_pins':score_pins,'prepared':entries,'references':references,'origin_wall_seconds':43200,
    'model_fits':32,'origins':ORIGINS,'fixed_recipe':estimator.COMMON,'round_cap':estimator.CAP,'patience':estimator.PATIENCE,
    'July':'Reuse completed16fit ordinary hurdle, no retraining or tuning from outer scores.',
    'scope':'June and August exposed development only; score after all32 new fits; equal-origin aggregation with existingJuly. External replication separate.',
    'final_test_read':False,'novelty_claim':False,'primary_promoted':False})
print(sha(HERE/'release_v1.json'),flush=True)
