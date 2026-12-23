import os
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONUTF8='1')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,argparse,time,datetime,subprocess,importlib.metadata as metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
WORK=Path(__file__).resolve().parent
def event(state,**kw):
    r={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (WORK/'events_v1.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)
def main(x):
    import psutil
    need(sha(x.release)==x.sha256,'Changed release');p=read(x.release)
    need(not (WORK/'events_v1.jsonl').exists(),'Existing controller;inspect instead of duplicate')
    event('WAITING_FOR_CONDITIONING_GPU',predecessor=x.predecessor)
    while True:
        try:prior=psutil.Process(x.predecessor);need(abs(prior.create_time()-x.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(HERE/'conditioning_v1/summary.json')['status']=='COMPLETE_CONDITIONING_ABLATION','Predecessor failed/incomplete')
    verify(p['pins'])
    for name,v in p['package_versions'].items():need(metadata.version(name)==v,'Changed package:'+name)
    root=WORK/'runs/run_v1';root.mkdir(parents=True,exist_ok=False);results=[];scores=[];failures=0
    for job in p['jobs']:
        arm,origin,meter=job['arm'],job['origin'],job['meter'];name=f'{origin}_Chronos2_meter{meter}'
        out=root/arm/name;out.parent.mkdir(exist_ok=True);start=time.perf_counter();event('RUNNING_JOB',**job)
        with (out.parent/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(WORK/'finetune_job.py'),'--arm',arm,'--meter',str(meter),'--panel',str(HERE/'prepared_main'/origin),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timeout=False
            try:code=proc.wait(timeout=p['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);code=proc.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        r={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-start,'path':str(out)}
        if status=='COMPLETE':r['result_sha256']=sha(out/'result.json')
        if (out/'failure.json').exists():r['failure']=read(out/'failure.json')
        results.append(r);event('JOB_TERMINAL',status=status,attempted=len(results),**job)
        failures=0 if status=='COMPLETE' else failures+1
        if meter==3 and all((root/arm/f'{origin}_Chronos2_meter{m}'/'result.json').exists() for m in range(4)):
            dest=WORK/'scoring_v1'/arm/origin;dest.parent.mkdir(parents=True,exist_ok=True)
            with (dest.parent/(origin+'.log')).open('w',encoding='utf-8') as log:
                scored=subprocess.run([sys.executable,'-u',str(WORK/'score_finetuning.py'),'--family','Chronos2','--arm',arm,'--origin',origin,'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT)
            scores.append({'arm':arm,'origin':origin,'returncode':scored.returncode});event('SCORING_TERMINAL',**scores[-1])
            if scored.returncode!=0:break
        if failures>=3:event('STOPPING_FOR_IMPLEMENTATION_REVIEW');break
    n=sum(r['status']=='COMPLETE' for r in results)
    write(WORK/'summary_v1.json',{'status':'COMPLETE_CHRONOS2_ADAPTATION_ABLATION' if n==len(p['jobs']) and all(s['returncode']==0 for s in scores) else 'ADAPTATION_INCOMPLETE_OR_FAILED',
          'completed_jobs':n,'planned_jobs':len(p['jobs']),'results':results,'scores':scores,'final_test_read':False,'primary_promoted':False,'novelty_claim':False})
    event('ADAPTATION_TERMINAL',completed=n,planned=len(p['jobs']))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);main(a.parse_args())
