import sys,datetime,py_compile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
ROOT=Path(__file__).resolve().parent
need(not (ROOT/'release_v1.json').exists(),'Already frozen')
prep=read(ROOT/'protocol_and_local_preparation_v1.json');pins=dict(prep['source_pins'])
for check,status in [('july_bridge_checks_v1.json','PASS_REAL_JULY_HEAD_BRIDGE_ALL_SIX_ARMS'),('runner_checks_v1.json','PASS_MULTI_SEED_CHUNK_FALLBACK_AND_REAL_JULY_PRODUCTION_REPLAY')]:
    packet=read(ROOT/check);need(packet['status']==status,'Failed check');verify(packet.get('source_pins',{}));pins.update(packet.get('source_pins',{}))
for item in prep['prepared_local_components']:pins[item['path']]=item['sha256']
for folder,name in [(RESEARCH/'stage3/hurdle_replication_v1','release_v2.json'),(RESEARCH/'external_candidates/cu_bems/hurdle_replication_v1','release_v1.json'),
                    (RESEARCH/'stage3/local_calendar_temperature','release_v1.json'),(RESEARCH/'external_candidates/cu_bems/local_calendar_temperature_v1','release_v1.json')]:
    p=folder/name;pins[str(p.resolve())]=sha(p)
for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.ps1'))+list(ROOT.glob('*v1.json')):
    pins[str(p.resolve())]=sha(p)
for name in ['score_sequence_family.py','analyse_fixed_history_blends_v1.py','history_baselines_v1.py']:
    p=HERE/name;pins[str(p.resolve())]=sha(p)
cu=RESEARCH/'external_candidates/cu_bems'
for name in ['monthly_target_store.py','score_external.py','external_metrics.py','paired_block_bootstrap.py','energy_application_diagnostics.py','feature_adapter.py']:
    p=cu/name;pins[str(p.resolve())]=sha(p)
path=HERE/'fixed_history_blends_v1/prediction_completion.json';pins[str(path.resolve())]=sha(path)
blend=read(path)
for item in blend['predictions']:
    if item['arm']=='half_weekly_mean28d':pins[item['path']]=blend['prediction_pins'][item['path']]
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
verify(pins)
write(ROOT/'release_v1.json',{'status':'FROZEN42_HURDLE_HISTORY_FORECASTS','created_at':datetime.datetime.now().astimezone().isoformat(),
    'pins':pins,'arms':prep['arms'],'origins':[{k:x[k] for k in ['dataset','origin']} for x in prep['prepared_local_components']],
    'new_model_fits':0,'planned_forecasts':42,'seed_handling':'Apply corrections per seed, then average log predictions; replay global parent exactly',
    'constants':'Four pseudo observations; 672-hour half-life; fixed before candidate outcome scoring',
    'scoring_gate':'All six arms on all seven origins before first candidate target scoring',
    'comparators':['ordinary global hurdle','fixed 50:50 hurdle/history forecast','direct LGB127/history blend','direct LGB127','external seasonal'],
    'limits':'Adaptive development; deterministic shrinkage; conventional components; contribution unproven. Main mixed meter units and one external physical building remain distinct.',
    'final_test_read':False,'novelty_claim':False})
print(sha(ROOT/'release_v1.json'),flush=True)
