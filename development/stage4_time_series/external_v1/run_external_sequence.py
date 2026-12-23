import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import argparse,datetime,subprocess,sys,time
import psutil
import importlib.metadata as metadata
from pathlib import Path
EXT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXT.parent))
from panel import *
HERE=EXT

def event(state,**kw):
    record={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (HERE/'events_v1.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)

def main(release,digest):
    need(sha(release)==digest,'Changed release');packet=read(release)
    root=HERE/'runs/run_v1';need(not root.exists(),'Existing sequence run; no automatic restart')
    event('VERIFYING_RELEASE');verify(packet['pins'])
    for name,version in packet['package_versions'].items():need(metadata.version(name)==version,'Changed package: '+name)
    need(read(HERE.parent/'summary_v2.json')['status']=='COMPLETE_SEQUENCE_PREDICTIONS','Predecessor GPU screen not completed')
    import psutil
    own=psutil.Process();excluded={own.pid}|{p.pid for p in own.parents()}
    for p in psutil.process_iter(['pid','cmdline','name']):
        if p.pid not in excluded and 'python' in (p.info['name'] or '').lower():
            cmd=' '.join(p.info['cmdline'] or [])
            need(not(str(RESEARCH) in cmd and any(x in cmd for x in ['gpu_job.py','sequence_job.py','sequence_job_v2.py','check_sequence_backend.py'])),'GPU lane occupied')
    root.mkdir(parents=True);results=[];consecutive_failures=0
    for job in packet['jobs']:
        name=f"{job['origin']}_{job['family']}_meter{job['meter']}";out=root/name;start=time.perf_counter()
        event('RUNNING_SEQUENCE_JOB',job=name)
        with (root/(name+'.log')).open('w',encoding='utf-8') as log:
            worker=subprocess.Popen([sys.executable,'-u',str(HERE/'sequence_job_v2.py'),'--family',job['family'],'--meter',str(job['meter']),'--panel',str(HERE/'prepared'/job['origin']),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'})
            event('SEQUENCE_WORKER_STARTED',job=name,worker_pid=worker.pid);timeout=False
            try:code=worker.wait(timeout=packet['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(worker.pid),'/T','/F'],capture_output=True,check=True);worker.wait(timeout=30);code=worker.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        item={**job,'status':status,'returncode':code,'path':str(out),'seconds':time.perf_counter()-start}
        if status=='COMPLETE':item['result_sha256']=sha(out/'result.json')
        if (out/'failure.json').exists():item['failure']=read(out/'failure.json')
        results.append(item);event('SEQUENCE_JOB_TERMINAL',job=name,result=status,attempted=len(results))
        consecutive_failures=0 if status=='COMPLETE' else consecutive_failures+1
        if consecutive_failures>=3:
            event('STOPPING_FOR_IMPLEMENTATION_REVIEW',reason='Three consecutive failed jobs; preserve all evidence before repair')
            break
    complete=sum(x['status']=='COMPLETE' for x in results)
    write(HERE/'summary_v1.json',{'status':'COMPLETE_SEQUENCE_PREDICTIONS' if complete==len(packet['jobs']) else 'SEQUENCE_RUN_FINISHED_WITH_FAILURES',
        'completed_jobs':complete,'planned_jobs':len(packet['jobs']),'results':results,'outer_labels_read':False,'accuracy_scoring_completed':False})
    event('SEQUENCE_RUN_TERMINAL',completed=complete,planned=len(results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--predecessor',type=int,required=True);p.add_argument('--started',type=float,required=True);a=p.parse_args()
    event('WAITING_FOR_MAIN_SEQUENCE_GPU',predecessor=a.predecessor)
    while True:
        try:prior=psutil.Process(a.predecessor);need(abs(prior.create_time()-a.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    main(a.release,a.sha256)

    if read(HERE/'summary_v1.json')['completed_jobs']==96:
        event('RUNNING_INDEPENDENT_EXTERNAL_SCORING')
        with (HERE/'scoring.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u',str(HERE/'score_external_sequence.py')],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'})
        need(result.returncode==0,'External scoring failed; preserve logs')
        event('COMPLETE_EXTERNAL_SEQUENCE_AND_SCORING')
