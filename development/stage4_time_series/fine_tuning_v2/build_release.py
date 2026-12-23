"""Bind the repaired worker and existing process reservation to the original recipe."""
from pathlib import Path
import ast,json,hashlib,datetime,sys
import psutil
H=Path(__file__).resolve().parent;TS=H.parent;OLD=TS/'fine_tuning_v1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
old=read(OLD/'release_v1.json');checks=read(H/'worker_checks.json')
assert checks['status']=='PASS_REPAIRED_WORKER_SELECTOR_REFIT_EVAL_RELOAD_ON_TINY_CPU_MODEL'
for p,h in checks['pins'].items():assert sha(p)==h
source=OLD/'score_finetuning.py';assert sha(source)==old['pins'][str(source.resolve())]
text=source.read_text(encoding='utf8')
needle="out=WORK/'runs/run_v1'/arm/f'{origin}_{family}_meter{meter}';r=read(out/'result.json')"
assert text.count(needle)==1
text=text.replace(needle,"out=forecast_path(origin,arm,meter);r=read(out/'result.json')").replace("WORK/'release_v1.json'","WORK/'release.json'")
helper='''def forecast_path(origin,arm,meter):
    complete=read(WORK/'prediction_completion.json')
    need(complete['status']=='COMPLETE24_ORIGINAL_ADAPTATION_JOBS_WITH_EVAL_REPAIR','Incomplete repair roster')
    release=read(WORK/'release.json')
    need(complete['release_sha256']==sha(WORK/'release.json'),'Changed repair release')
    jobs={(j['origin'],j['arm'],j['meter']) for j in release['jobs']}
    results=complete['results']
    need(len(results)==24 and {(j['origin'],j['arm'],j['meter']) for j in results}==jobs,'Wrong repaired job inventory')
    for item in results:need(sha(Path(item['path'])/'result.json')==item['result_sha256'],'Changed repaired receipt')
    matched=[j for j in results if (j['origin'],j['arm'],j['meter'])==(origin,arm,meter)]
    need(len(matched)==1,'Nonunique job')
    return Path(matched[0]['path'])

'''
text=text.replace('def score(family,origin,dest,arm):',helper+'def score(family,origin,dest,arm):')
ast.parse(text);dest=H/'score_finetuning.py'
if dest.exists():assert dest.read_text(encoding='utf8')==text
else:dest.write_text(text,encoding='utf8')
def binding(pid,fragment):
    p=psutil.Process(pid);assert fragment in ' '.join(p.cmdline())
    return dict(pid=pid,created=p.create_time(),command_fragment=fragment)
dispatcher=binding(22392,'fine_tuning_v1/run_finetuning.py')
active_wrapper=binding(70064,'finetune_job.py');active_worker=binding(45952,'finetune_job.py')
downstream=binding(61784,'additional_sequence_v1/run.py')
assert psutil.Process(active_wrapper['pid']).ppid()==dispatcher['pid']
assert psutil.Process(active_worker['pid']).ppid()==active_wrapper['pid']
assert not (OLD/'summary_v1.json').exists()
# Verify source recovery can be authenticated before acquiring the reservation.
sys.path.insert(0,str(H))
from recover_job import completed_source
job=OLD/'runs/run_v1/full_finetune/2016-07-01_Chronos2_meter0'
steps,recovery_pins=completed_source(job);assert steps==200
for name in ['repair_queue.py','recover_job.py','finetune_job.py','score_finetuning.py']:
    ast.parse((H/name).read_text())
pins={**old['pins'],str((OLD/'release_v1.json').resolve()):sha(OLD/'release_v1.json')}
for name in ['build_worker.py','build_release.py','finetune_job.py','recover_job.py','repair_queue.py','score_finetuning.py','worker_checks.json','worker_patch_manifest.json']:
    pins[str((H/name).resolve())]=sha(H/name)
r=dict(status='FROZEN_ORIGINAL24_JOB_ROSTER_WITH_INFERENCE_MODE_REPAIR',created_at=datetime.datetime.now().astimezone().isoformat(),original_release_sha256=sha(OLD/'release_v1.json'),pins=pins,jobs=old['jobs'],fixed_recipe=old['fixed_recipe'],wall_seconds_per_job=old['wall_seconds_per_job'],package_versions=old['package_versions'],dispatcher=dispatcher,active_wrapper=active_wrapper,active_worker=active_worker,downstream=downstream,repair='Only eval-mode inference changes; no training budget, hyperparameter, seed, split, metric, fallback or tolerance change.',completed_predictions_reused=True,saved_failed_refits_recovered_without_training=True,original_failures_preserved=True,all24_forecasts_before_repair_scoring=True,legacy_completion_policy='Previously nonexistent summary_v1.json will explicitly reference the verified combined v2 summary only after all24 jobs and6 score groups complete.',final_test_read=False,new_architecture_search=False)
assert len(r['jobs'])==24 and len({(j['arm'],j['origin'],j['meter']) for j in r['jobs']})==24
with (H/'release.json').open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
with (H/'prelaunch_checks.json').open('x',encoding='utf8') as f:json.dump(dict(status='PASS_REPAIR_PATCH_SYNTAX_ORIGINAL_RECIPE24_AND_KNOWN_SAVED_REFIT_BINDING',release_sha256=sha(H/'release.json'),known_recovery_source=str(job),known_recovery_pins=recovery_pins,known_selected_steps=steps,process_bindings=[dispatcher,active_wrapper,active_worker,downstream],GPU_project_validation_complete=False),f,ensure_ascii=False,indent=2)
print(json.dumps(dict(release_sha256=sha(H/'release.json'),process_bindings=[dispatcher,active_wrapper,active_worker,downstream]),ensure_ascii=False))
