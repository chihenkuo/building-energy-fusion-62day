"""Continue the original fixed roster while the old dispatcher reserves its GPU lane.

Only the old waiting dispatcher is suspended. Its active training child finishes.
After every repaired forecast and score exists, a transparent combined completion
manifest releases the unchanged downstream queue. Original failures are retained.
"""
import os
os.environ['PYTHONUTF8']='1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,time,json,hashlib,subprocess,argparse,traceback,datetime
from pathlib import Path
import psutil
H=Path(__file__).resolve().parent;TS=H.parent;OLD=TS/'fine_tuning_v1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def need(x,msg):
    if not x:raise RuntimeError(msg)
def write(p,data):
    with Path(p).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def verify(pins):
    for p,d in pins.items():need(sha(p)==d,'Changed pinned artifact: '+p)
def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (H/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def live(binding):
    try:p=psutil.Process(binding['pid'])
    except psutil.NoSuchProcess:return None
    need(abs(p.create_time()-binding['created'])<.01,'PID reused')
    need(binding['command_fragment'] in ' '.join(p.cmdline()),'Unexpected process command')
    return p
def validate_result(path,job):
    r=read(path/'result.json')
    need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','Incomplete prediction')
    need(r['family']=='Chronos2' and r['meter']==job['meter'] and r['origin']==job['origin'],'Wrong job receipt')
    need(r['details']['arm']==job['arm'] and not r['outer_target_values_read'] and not r['final_test_read'],'Wrong scope')
    verify(r['artifact_pins']);need(sha(path/'predictions_with_fallback_required.parquet')==r['prediction_sha256'],'Forecast hash mismatch')
    return r
def terminal_mode(path):
    if (path/'result.json').exists():return 'reuse_complete'
    if (path/'failure.json').exists():return 'recover_saved_refit'
    need(not path.exists(),'Partial job requires explicit review')
    return 'run_fixed_worker'

def main(digest):
    release=H/'release.json';need(sha(release)==digest,'Release mismatch');r=read(release);verify(r['pins'])
    need(not (H/'events.jsonl').exists(),'Existing repair supervisor')
    prior=live(r['dispatcher']);need(prior is not None,'Dispatcher vanished before takeover')
    need(live(r['active_worker']) is not None,'Active worker vanished before takeover; rebind')
    need(live(r['active_wrapper']) is not None,'Active wrapper vanished before takeover; rebind')
    need(live(r['downstream']) is not None,'Downstream reservation vanished')
    need(not (OLD/'summary_v1.json').exists(),'Original dispatcher already finalized')
    allowed={r['active_worker']['pid'],r['active_wrapper']['pid']}
    need({p.pid for p in prior.children(recursive=True)}==allowed,'Unexpected active children')
    prior.suspend();event('OLD_DISPATCHER_SUSPENDED_ACTIVE_CHILD_UNCHANGED',dispatcher=r['dispatcher'],active_worker=r['active_worker'])
    write(H/'takeover_receipt.json',dict(dispatcher=r['dispatcher'],active_worker=r['active_worker'],active_wrapper=r['active_wrapper'],downstream=r['downstream'],original_children_preserved=True,release_sha256=digest))
    while live(r['active_worker']) is not None or live(r['active_wrapper']) is not None:
        need(live(r['dispatcher']) is not None,'GPU reservation lost');time.sleep(20)
    event('ORIGINAL_ACTIVE_WORKER_TERMINAL')
    verify(r['pins']);records=[];root=H/'runs';root.mkdir(exist_ok=False)
    for job in r['jobs']:
        origin,arm,meter=job['origin'],job['arm'],job['meter'];name=f'{origin}_Chronos2_meter{meter}'
        old=OLD/'runs/run_v1'/arm/name;mode=terminal_mode(old)
        if mode=='reuse_complete':path=old
        else:
            path=root/arm/name;path.parent.mkdir(exist_ok=True)
            script=H/('recover_job.py' if mode=='recover_saved_refit' else 'finetune_job.py')
            cmd=[sys.executable,'-u',str(script),'--meter',str(meter),'--panel',str(TS/'prepared_main'/origin),'--output',str(path)]
            cmd+=['--source',str(old)] if mode=='recover_saved_refit' else ['--arm',arm]
            need(live(r['dispatcher']) is not None,'GPU reservation lost')
            with (path.parent/(name+'.log')).open('x',encoding='utf8') as log:
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                event('WORKER_STARTED',worker_pid=proc.pid,mode=mode,**job)
                try:code=proc.wait(timeout=r['wall_seconds_per_job'])
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);raise RuntimeError('Original per-job wall cap reached')
            need(code==0,'Repaired worker failed; reservation retained for review')
        validate_result(path,job)
        records.append(dict(**job,path=str(path),result_sha256=sha(path/'result.json'),mode=mode))
        event('FORECAST_COMPLETE',**job,mode=mode,completed=len(records))
    need(len(records)==24,'Incomplete fixed roster')
    verify(r['pins'])
    write(H/'prediction_completion.json',dict(status='COMPLETE24_ORIGINAL_ADAPTATION_JOBS_WITH_EVAL_REPAIR',release_sha256=digest,results=records,original_failure_records_preserved=True,final_test_read=False))
    scores=[]
    for origin in ['2016-07-01','2016-06-01','2016-08-01']:
        for arm in ['expanded_no_update','full_finetune']:
            dest=H/'scoring'/arm/origin;dest.parent.mkdir(parents=True,exist_ok=True)
            with (dest.parent/(origin+'.log')).open('x',encoding='utf8') as log:
                code=subprocess.run([sys.executable,'-u',str(H/'score_finetuning.py'),'--family','Chronos2','--arm',arm,'--origin',origin,'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT).returncode
            need(code==0,'Repaired scorer failed')
            scores.append(dict(arm=arm,origin=origin,path=str(dest/'summary.json'),sha256=sha(dest/'summary.json')))
    verify(r['pins'])
    summary=dict(status='COMPLETE_CHRONOS2_ADAPTATION_ABLATION',completed_jobs=24,planned_jobs=24,results=records,scores=scores,effective_release=str(release),effective_release_sha256=digest,worker_revision='v2 explicit eval mode; completed v1 controls reused; failed saved refits recovered',original_controller_superseded=True,original_failure_records_preserved=True,final_test_read=False,primary_promoted=False,novelty_claim=False)
    write(H/'summary.json',summary)
    # This previously nonexistent legacy entry point is the explicit combined
    # completion manifest, not a relabeling of either failed original job.
    write(OLD/'summary_v1.json',{**summary,**{'compatibility_entry_point':True,'authoritative_summary':str(H/'summary.json'),'authoritative_summary_sha256':sha(H/'summary.json')}})
    prior=live(r['dispatcher']);need(prior is not None and not prior.children(recursive=True),'Unsafe dispatcher retirement')
    prior.terminate();prior.wait(timeout=30)
    event('COMPLETE_REPAIR_DOWNSTREAM_RELEASED',summary=str(H/'summary.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);a=p.parse_args()
    try:main(a.sha256)
    except Exception:
        event('REPAIR_FAILED_RESERVATION_RETAINED',traceback=traceback.format_exc());raise
