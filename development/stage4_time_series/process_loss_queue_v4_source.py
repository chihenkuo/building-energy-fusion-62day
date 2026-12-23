"""Run the already frozen queue after confirmed loss of its process tree.

One serial supervisor owns the lane. Completed jobs are authenticated and reused;
the interrupted selector is restarted in a separate directory at the same seed.
No existing controller, training artifact or failure record is overwritten.
"""
import os
os.environ['PYTHONUTF8']='1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import sys,json,hashlib,subprocess,argparse,datetime,traceback,msvcrt
from pathlib import Path
import psutil
H=Path(__file__).resolve().parent;TS=H.parent;OLD=TS/'fine_tuning_v1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def need(ok,message):
    if not ok:raise RuntimeError(message)
def write(p,value):
    with Path(p).open('x',encoding='utf8') as f:json.dump(value,f,indent=2,ensure_ascii=False)
def verify(pins):
    for p,d in pins.items():need(sha(p)==d,'Changed artifact: '+p)
def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (H/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def validate(path,job):
    r=read(path/'result.json')
    need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','Incomplete forecast')
    need(r['family']=='Chronos2' and r['meter']==job['meter'] and r['details']['arm']==job['arm'],'Wrong job')
    need(datetime.datetime.fromisoformat(r['origin'])==datetime.datetime.fromisoformat(job['origin']),'Wrong origin')
    need(not r['outer_target_values_read'] and not r['final_test_read'],'Wrong data scope')
    verify(r['artifact_pins']);need(sha(path/'predictions_with_fallback_required.parquet')==r['prediction_sha256'],'Forecast changed')
def command(args,log,timeout=None,**info):
    with log.open('x',encoding='utf8') as f:
        p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)
        created=psutil.Process(p.pid).create_time()
        event('WORKER_STARTED',worker_pid=p.pid,worker_created=created,**info)
        try:code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,check=True)
            p.wait(timeout=30);raise RuntimeError('Original per-job wall limit reached')
    need(code==0,'Worker terminal failure; inspect preserved log '+str(log))
    return p.pid,created
def main(digest):
    need(sha(H/'release.json')==digest,'Release mismatch');r=read(H/'release.json')
    need(not (H/'events.jsonl').exists(),'Existing controller; inspect live state')
    need(all(not psutil.pid_exists(pid) for pid in r['missing_prior_pids']),'Prior process ID live; review identity')
    verify(r['pins'])
    event('CONTINUATION_AFTER_VERIFIED_PROCESS_LOSS',reused_jobs=7,planned_jobs=24)
    (H/'runs').mkdir(exist_ok=False);records=[]
    for j in r['jobs']:
        path=Path(j['path'])
        if j['mode']!='reuse_complete':
            path.parent.mkdir(exist_ok=True)
            command([sys.executable,'-u',str(H/'finetune_job.py'),'--meter',str(j['meter']),
                '--panel',str(TS/'prepared_main'/j['origin']),'--output',str(path),'--arm',j['arm']],
                path.parent/(path.name+'.log'),r['wall_seconds_per_job'],mode=j['mode'],
                origin=j['origin'],arm=j['arm'],meter=j['meter'])
        validate(path,j)
        records.append({k:j[k] for k in ['origin','arm','meter','mode','path']}|{'result_sha256':sha(path/'result.json')})
        event('FORECAST_COMPLETE',completed=len(records),origin=j['origin'],arm=j['arm'],meter=j['meter'])
    need(len(records)==24,'Incomplete fixed roster');verify(r['pins'])
    write(H/'prediction_completion.json',dict(status='COMPLETE24_ORIGINAL_ADAPTATION_JOBS_WITH_EVAL_REPAIR',
        release_sha256=digest,results=records,process_loss_restart_disclosed=True,final_test_read=False))
    scores=[]
    for origin in ['2016-07-01','2016-06-01','2016-08-01']:
        for arm in ['expanded_no_update','full_finetune']:
            out=H/'scoring'/arm/origin;out.parent.mkdir(parents=True,exist_ok=True)
            command([sys.executable,'-u',str(H/'score_finetuning.py'),'--family','Chronos2','--arm',arm,
                '--origin',origin,'--output',str(out)],out.parent/(origin+'.log'),phase='development_scoring')
            scores.append(dict(arm=arm,origin=origin,path=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    verify(r['pins'])
    summary=dict(status='COMPLETE_CHRONOS2_ADAPTATION_ABLATION',completed_jobs=24,planned_jobs=24,
        results=records,scores=scores,effective_release=str(H/'release.json'),effective_release_sha256=digest,
        worker_revision='Byte-identical v3 eval-mode worker; 7 complete jobs reused; one interrupted selector restarted at fixed seed in new directory',
        process_loss_audit=str(H/'process_loss_audit.json'),original_controller_superseded=True,
        original_failure_records_preserved=True,final_test_read=False,primary_promoted=False,novelty_claim=False)
    write(H/'summary.json',summary)
    write(OLD/'summary_v1.json',summary|dict(compatibility_entry_point=True,authoritative_summary=str(H/'summary.json'),
        authoritative_summary_sha256=sha(H/'summary.json')))
    event('COMPLETE_CHRONOS_REPAIR')
    # The downstream scripts themselves still check predecessor completion,
    # original release/package pins, per-job budgets and complete scoring gates.
    for item in r['downstream_chain']:
        verify(r['pins'])
        oldpid=item['original_controller_pid']
        need(not psutil.pid_exists(oldpid),'Historical PID reused; review before launch')
        root=TS/item['folder']
        command([sys.executable,'-u',item['runner'],'--release',item['release'],'--sha256',item['release_sha256'],
            '--predecessor',str(oldpid),'--started','0'],H/(item['folder']+'.log'),phase='downstream_queue',folder=item['folder'])
        need((root/'summary_v1.json').exists(),'Downstream returned incomplete; later jobs remain stopped')
        event('DOWNSTREAM_COMPLETE',folder=item['folder'],summary_sha256=sha(root/'summary_v1.json'))
    write(H/'queue_completion.json',dict(status='COMPLETE_ORIGINAL_FIXED_GPU_QUEUE',release_sha256=digest,final_test_read=False))
    event('COMPLETE_ORIGINAL_FIXED_GPU_QUEUE')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);args=a.parse_args()
    # OS releases this lock if the controller disappears. Existence alone is not
    # treated as proof of liveness or an authorization to restart.
    with (H/'lane.lock').open('a+b') as lane:
        lane.seek(0);lane.write(b'1');lane.flush();lane.seek(0)
        msvcrt.locking(lane.fileno(),msvcrt.LK_NBLCK,1)
        try:main(args.sha256)
        except Exception:
            event('FAILED_REQUIRES_REVIEW',traceback=traceback.format_exc());raise
