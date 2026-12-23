from pathlib import Path
import json, hashlib, py_compile
HERE=Path(__file__).resolve().parent
SRC=HERE/'timexl_numeric_v1'; DST=HERE/'timexl_numeric_budget800_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
assert not DST.exists();DST.mkdir()
parents={}
for name in ['models.py','worker.py','sequence_job_cpu.py','run.py','score_main.py','score_external.py','check_models.py']:
    p=SRC/name;parents[str(p)]=sha(p);s=p.read_text(encoding='utf-8')
    if name=='models.py':s=replace_once(s,'def make_model(family,*,steps=200,','def make_model(family,*,steps=800,')
    if name=='worker.py':
        s=replace_once(s,'import sequence_models_v2 as base','import sequence_models_budget800 as base')
        s=replace_once(s,'200 selector steps maximum','800 selector steps maximum')
        s=replace_once(s,"detail.update(future_covariates=[]", "detail.update(selector_budget_steps=800, budget_sensitivity=True, future_covariates=[]")
    if name=='run.py':
        anchor="event('STARTING_INDEPENDENT_CPU_NUMERIC_COMPONENT_EXPERIMENT')"
        s=replace_once(s,anchor,anchor+"\n    # Require the complete original paired experiment before starting this extension.\n    predecessor=ROOT.parent/'timexl_numeric_v1/summary_v1.json'\n    need(predecessor.exists(),'Original 200-step comparison not complete')\n    need(read(predecessor)['status']=='COMPLETE_TWO_TIMEXL_NUMERIC_COMPONENTS_TWO_DATASET_COMPARISON','Original comparison incomplete')")
    if name=='check_models.py':
        s=replace_once(s,'m=make_model(family,steps=2)','m=make_model(family,steps=225,selection=False)')
        s=replace_once(s,'nf.fit(df=frame,val_size=HORIZON)','nf.fit(df=frame,val_size=0)')
        s=replace_once(s,'synthetic_steps=2','synthetic_steps=225')
        s=replace_once(s,"write(ROOT/'backend_checks.json'", "write(ROOT/'backend_checks.json'")
    (DST/name).write_text(s,encoding='utf-8')
p=HERE/'sequence_models_v2.py';s=p.read_text(encoding='utf-8');parents[str(p)]=sha(p)
s=replace_once(s,'need(0<steps<=200,','need(0<steps<=800,')
s=replace_once(s,"'budget_cap_binding':steps==200","'budget_cap_binding':steps==800")
(DST/'sequence_models_budget800.py').write_text(s,encoding='utf-8')
for p in DST.glob('*.py'):py_compile.compile(str(p),doraise=True)
audit=SRC/'training_budget_audits/20261009T213347Z/audit.json'
assert json.loads(audit.read_text(encoding='utf-8'))['completed_jobs']==15
for p,h in parents.items():assert sha(Path(p))==h
(DST/'derivation.json').write_text(json.dumps(dict(parent_pins=parents,trigger_audit=str(audit),trigger_sha256=sha(audit),
    changes=['Default selector budget200 to800 for both families','Selector acceptance and cap reporting800','Receipt budget identification','Require original complete experiment before launch'],
    unchanged=['architecture','seed','learning rate','early stopping patience','25-step validation interval','training and scoring data boundaries','fixed fallback','target decoder','metric'],
    synthetic_check_steps=225,original_files_modified=False),ensure_ascii=False,indent=2),encoding='utf-8')
print(str(DST))
