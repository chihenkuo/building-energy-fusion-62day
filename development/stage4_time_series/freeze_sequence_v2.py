import datetime
import importlib.metadata as metadata
from panel import *
from sequence_models_v2 import FAMILIES

need(read(HERE/'backend_checks_v1.json')['status']=='PASS_SEQUENCE_BACKEND_AND_TARGET_BOUNDARY_CHECKS','Backend checks missing')
need(read(HERE/'foundation_backend_checks_v1.json')['status']=='PASS_BOTH_FOUNDATION_BACKENDS','Foundation checks missing')
need(read(HERE/'selector_checks_v2.json')['status']=='PASS_FULL1488_HOUR_SELECTOR_REFIT_AND_SAVE','Repaired selector not verified')
pins={}
for p in HERE.glob('*.py'):pins[str(p.resolve())]=sha(p)
for name in ['selector_checks_v2.json','backend_checks_v1.json','foundation_backend_checks_v1.json','panel_checks_v1.json','protocol_draft_v1.json','model_hub_registry.json']:
    p=HERE/name;pins[str(p.resolve())]=sha(p)
for p in (HERE/'prepared_main').glob('*/manifest.json'):
    pins[str(p.resolve())]=sha(p);pins.update(read(p)['artifact_pins'])
for p in (HERE/'weights').rglob('*'):
    if p.is_file() and '.cache' not in p.parts:pins[str(p.resolve())]=sha(p)
import neuralforecast,chronos,timesfm3
for module in [neuralforecast,chronos,timesfm3]:
    for p in Path(module.__file__).parent.rglob('*.py'):pins[str(p.resolve())]=sha(p)
packet={'status':'FROZEN_96_FULL_HORIZON_GPU_SEQUENCE_JOB_RELEASE','created_at':datetime.datetime.now().astimezone().isoformat(),
    'pins':pins,'package_versions':{n:metadata.version(n) for n in ['torch','neuralforecast','chronos-forecasting','timesfm','numpy','pandas','pyarrow','pytorch-lightning','transformers','huggingface-hub']},
    'jobs':[{'origin':o,'family':f,'meter':m} for o in ['2016-07-01','2016-06-01','2016-08-01'] for f in FAMILIES for m in range(4)],
    'wall_seconds_per_job':5400,'GPU':'RTX3090, single serial worker','cpu_threads_per_worker':2,
    'selector_budget':{'max_steps':200,'validation_every_steps':25,'patience_checks':3,'selection_block_hours':HORIZON,'refit':'Selected number of steps, all preorigin data'},
    'forecast_hours':HORIZON,'context_hours':CONTEXT,'neural_fit_count_if_all_complete':144,'foundation_jobs':24,
    'input_information':'28day past targets; observed weather conditional for exogenous-capable architectures. DLinear/PatchTST history-only.',
    'missingness':'Native loss/scaler masks; zero input placeholders for task-trained networks. Chronos NaN handling; TimesFM history-only interpolation. Native architecture treatment retained and documented.',
    'ineligible_forecasts':'Retained in row mapping, require identical fixed LGB127 fallback before all-row comparison.',
    'pretraining_overlap':'Not yet resolved; results cannot support independent zero-shot claims.',
    'cap_policy':'Resource limits and training caps reported; this fixed compact configuration is not architecture-specific HPO exhaustion.',
    'no_final_test':True,'no_accuracy_claim_before_independent_scoring':True}
packet['repair']='V1 model training reached validation but caller callback object was deep-copied by NeuralForecast. V2 selects from persisted validation curve; same model/data/budgets. Original failed evidence preserved.'
p=HERE/'release_v2.json';write(p,packet);print(sha(p),len(packet['jobs']),flush=True)
