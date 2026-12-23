"""Exercise repaired score inventory and queue guards without process mutations."""
from pathlib import Path
import tempfile,json,sys,hashlib
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import repair_queue as q
import score_finetuning as score
import recover_job as recovery
def put(p,v):p.write_text(json.dumps(v),encoding='utf8')
def rejects(fn):
    try:fn()
    except (RuntimeError,ValueError,AssertionError,FileNotFoundError):return
    raise AssertionError('Malformed case accepted')
r=json.loads((H/'release.json').read_text());negative=0
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);score.WORK=root;put(root/'release.json',{'jobs':r['jobs']})
    results=[]
    for i,j in enumerate(r['jobs']):
        folder=root/str(i);folder.mkdir();put(folder/'result.json',{'fixture':i})
        results.append({**j,'path':str(folder),'result_sha256':q.sha(folder/'result.json')})
    completion=dict(status='COMPLETE24_ORIGINAL_ADAPTATION_JOBS_WITH_EVAL_REPAIR',release_sha256=q.sha(root/'release.json'),results=results)
    def save(c):put(root/'prediction_completion.json',c)
    save(completion)
    for j in results:assert score.forecast_path(j['origin'],j['arm'],j['meter'])==Path(j['path'])
    first=results[0];call=lambda:score.forecast_path(first['origin'],first['arm'],first['meter'])
    for bad in [{**completion,'status':'INCOMPLETE'},{**completion,'release_sha256':'0'*64},{**completion,'results':results[:-1]},{**completion,'results':results[:-1]+[results[0]]}]:
        save(bad);rejects(call);negative+=1
    save(completion);put(Path(results[0]['path'])/'result.json',{'changed':True});rejects(call);negative+=1
    missing=root/'not_started';assert q.terminal_mode(missing)=='run_fixed_worker'
    partial=root/'partial';partial.mkdir();rejects(lambda:q.terminal_mode(partial));negative+=1
    put(partial/'failure.json',{'fixture':True});assert q.terminal_mode(partial)=='recover_saved_refit'
    put(partial/'result.json',{'fixture':True});assert q.terminal_mode(partial)=='reuse_complete'
    rejects(lambda:q.live({**r['dispatcher'],'created':r['dispatcher']['created']-100}));negative+=1
    # Real-source validator must reject arbitrary failures before treating a model as recoverable.
    put(partial/'failure.json',{'error':'other failure','traceback':'unrelated'});rejects(lambda:recovery.completed_source(partial));negative+=1
sources=[]
for meter in [0,1]:
    p=H.parent/'fine_tuning_v1/runs/run_v1/full_finetune'/f'2016-07-01_Chronos2_meter{meter}'
    steps,pins=recovery.completed_source(p);sources.append(dict(meter=meter,steps=steps,pins=pins))
result=dict(status='PASS24_SCORE_PATHS_8_INVALID_CASES_AND_TWO_REAL_RECOVERABLE_REFITS',score_paths_checked=24,invalid_cases_rejected=negative,real_recovery_sources=sources,source_pins={str(H/n):q.sha(H/n) for n in ['repair_queue.py','score_finetuning.py','recover_job.py','release.json','check_queue_contracts.py']},processes_modified=False,project_forecasts_generated=False,target_payload_read=False)
assert negative==8
with (H/'queue_contract_checks.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(result['status'])
