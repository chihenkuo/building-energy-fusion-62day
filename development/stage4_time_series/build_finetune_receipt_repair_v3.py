"""Derive a new controller release after a verified terminal receipt-format error."""
from pathlib import Path
import ast,json,hashlib,datetime,sys
import psutil
TS=Path(__file__).resolve().parent;V2=TS/'fine_tuning_v2';H=TS/'fine_tuning_v3';OLD=TS/'fine_tuning_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
prior=read(V2/'release.json')
for path,digest in prior['pins'].items():assert sha(path)==digest
events=[json.loads(x) for x in (V2/'events.jsonl').read_text().splitlines()]
assert events[-1]['state']=='REPAIR_FAILED_RESERVATION_RETAINED' and 'Wrong job receipt' in events[-1]['traceback']
assert not psutil.pid_exists(events[-1]['pid'])
dispatcher=psutil.Process(prior['dispatcher']['pid'])
assert dispatcher.create_time()==prior['dispatcher']['created'] and dispatcher.status()==psutil.STATUS_STOPPED
assert not dispatcher.children(recursive=True)
assert not psutil.pid_exists(prior['active_worker']['pid']) and not psutil.pid_exists(prior['active_wrapper']['pid'])
downstream=psutil.Process(prior['downstream']['pid']);assert downstream.create_time()==prior['downstream']['created']
assert not (OLD/'summary_v1.json').exists() and not list((V2/'runs').iterdir())
assert not H.exists();H.mkdir()
for name in ['finetune_job.py','recover_job.py','score_finetuning.py']:
    (H/name).write_bytes((V2/name).read_bytes())
code=(V2/'repair_queue.py').read_text(encoding='utf8')
old="r['origin']==job['origin']"
assert code.count(old)==1
code=code.replace(old,"datetime.datetime.fromisoformat(r['origin'])==datetime.datetime.fromisoformat(job['origin'])")
start=code.index("    need(live(r['active_worker']) is not None")
end=code.index("    verify(r['pins']);records=[]",start)
replacement='''    need(live(r['downstream']) is not None,'Downstream reservation vanished')
    need(prior.status()==psutil.STATUS_STOPPED and not prior.children(recursive=True),'Original dispatcher is not safely reserved')
    need(not psutil.pid_exists(r['terminal_supervisor_pid']),'Prior supervisor still alive')
    need(not (OLD/'summary_v1.json').exists(),'Original dispatcher already finalized')
    event('RESUMED_VERIFIED_SUSPENDED_RESERVATION',dispatcher=r['dispatcher'],prior_release=r['prior_repair_release'])
    write(H/'takeover_receipt.json',dict(dispatcher=r['dispatcher'],downstream=r['downstream'],prior_release=r['prior_repair_release'],original_active_worker_terminal=True,release_sha256=digest))
'''
code=code[:start]+replacement+code[end:]
code=code.replace("worker_revision='v2 explicit eval mode; completed v1 controls reused; failed saved refits recovered'", "worker_revision='v2 eval-mode worker unchanged; v3 controller validates equivalent midnight dates; completed v1 controls reused and failed saved refits recovered'")
ast.parse(code);(H/'repair_queue.py').write_text(code,encoding='utf8')
sys.path.insert(0,str(H));import repair_queue as q
valid=[]
for meter in range(4):
    job={'origin':'2016-07-01','meter':meter,'arm':'expanded_no_update'}
    path=OLD/'runs/run_v1/expanded_no_update'/f'2016-07-01_Chronos2_meter{meter}'
    r=q.validate_result(path,job);valid.append(dict(meter=meter,path=str(path),sha256=sha(path/'result.json'),receipt_origin=r['origin']))
    try:q.validate_result(path,{**job,'origin':'2016-07-02'})
    except RuntimeError:pass
    else:raise AssertionError('Wrong date accepted')
# Exact worker/scorer/recovery implementation retention, separate output location.
for name in ['finetune_job.py','recover_job.py','score_finetuning.py']:assert sha(H/name)==sha(V2/name)
pins={**prior['pins'],str((V2/'release.json').resolve()):sha(V2/'release.json'),str((V2/'events.jsonl').resolve()):sha(V2/'events.jsonl'),str(Path(__file__).resolve()):sha(__file__)}
for name in ['finetune_job.py','recover_job.py','score_finetuning.py','repair_queue.py']:pins[str((H/name).resolve())]=sha(H/name)
for item in valid:pins[str(Path(item['path'])/'result.json')]=item['sha256']
release={**prior,'created_at':datetime.datetime.now().astimezone().isoformat(),'pins':pins,
    'status':'FROZEN_ORIGINAL24_JOB_ROSTER_RECEIPT_DATE_REPAIR_V3','prior_repair_release':str(V2/'release.json'),
    'prior_repair_release_sha256':sha(V2/'release.json'),'terminal_supervisor_pid':events[-1]['pid'],
    'controller_repair':'Compare parsed exact naive midnight timestamps; preserve date, meter, arm, family, scope and artifact checks. Resume only the verified suspended reservation after all prior children and supervisor are terminal.',
    'legacy_completion_policy':'Explicit combined v3 completion only after all24 forecasts and six score groups; original failures remain preserved.'}
with (H/'release.json').open('x',encoding='utf8') as f:json.dump(release,f,ensure_ascii=False,indent=2)
report=dict(status='PASS_FOUR_REAL_COMPLETE_RECEIPTS_AND_FOUR_WRONG_DATE_REJECTIONS',
    checked_at=datetime.datetime.now().astimezone().isoformat(),release_sha256=sha(H/'release.json'),
    actual_receipts=valid,worker_recovery_scorer_bytes_unchanged=True,prior_supervisor_terminal=True,
    original_dispatcher_status=dispatcher.status(),original_dispatcher_children=[],downstream_alive=True,
    processes_mutated=False,targets_read=False,new_model_runs=0)
with (H/'prelaunch_checks.json').open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
print(json.dumps(report,ensure_ascii=False))
