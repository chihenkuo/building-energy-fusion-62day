import os
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONUTF8='1')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
import sys,argparse,time,subprocess,datetime,importlib.metadata as metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
WORK=Path(__file__).resolve().parent


def event(state,**kw):
    r={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (WORK/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)


def main(args):
    import psutil
    need(sha(args.release)==args.sha256,'Changed conditioning release');p=read(args.release)
    need(not (WORK/'events.jsonl').exists(),'Controller already launched; inspect instead of duplicate')
    event('WAITING_FOR_TABULAR_SCALING_GPU',predecessor=args.predecessor)
    while True:
        try:prior=psutil.Process(args.predecessor);need(abs(prior.create_time()-args.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(RESEARCH/'stage4_neural_foundation/scaling_v1/summary.json')['status']=='COMPLETE_GPU_SCALING_SCREEN','Predecessor incomplete; inspect failures')
    verify(p['pins'])
    for k,v in p['package_versions'].items():need(metadata.version(k)==v,'Changed package:'+k)
    need(read(WORK/'checks_v1.json')['status']=='PASS_CONDITIONING_CONTRACT_AND_CHECKPOINT_RECIPE','Missing verified conditioning checks')
    root=WORK/'runs/run_v1';root.mkdir(parents=True,exist_ok=False);results=[];scoring=[];failures=0
    for job in p['jobs']:
        arm,origin,family,meter=job['arm'],job['origin'],job['family'],job['meter']
        name=f'{origin}_{family}_meter{meter}';out=root/arm/name;out.parent.mkdir(exist_ok=True)
        event('RUNNING_CONDITIONING_JOB',**job);start=time.perf_counter()
        with (root/arm/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(WORK/'conditioning_job.py'),'--arm',arm,'--family',family,'--meter',str(meter),'--panel',str(HERE/'prepared_main'/origin),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timeout=False
            try:code=proc.wait(timeout=p['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);code=proc.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        r={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-start,'path':str(out)}
        if status=='COMPLETE':r['result_sha256']=sha(out/'result.json')
        if (out/'failure.json').exists():r['failure']=read(out/'failure.json')
        results.append(r);event('JOB_TERMINAL',**job,status=status,attempted=len(results))
        failures=0 if status=='COMPLETE' else failures+1
        if meter==3 and all((root/arm/f'{origin}_{family}_meter{m}'/'result.json').exists() for m in range(4)):
            dest=WORK/'scoring_v1'/arm/f'{origin}_{family}';dest.parent.mkdir(parents=True,exist_ok=True)
            with (dest.parent/(dest.name+'.log')).open('w',encoding='utf-8') as log:
                scored=subprocess.run([sys.executable,'-u',str(WORK/'score_conditioning.py'),'--arm',arm,'--family',family,'--origin',origin,'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT)
            scoring.append({'arm':arm,'family':family,'origin':origin,'returncode':scored.returncode})
            event('SCORING_TERMINAL',**scoring[-1])
            if scored.returncode!=0:break
        if failures>=3:
            event('STOPPING_FOR_IMPLEMENTATION_REVIEW');break
    completed=sum(r['status']=='COMPLETE' for r in results)
    write(WORK/'summary.json',{'status':'COMPLETE_CONDITIONING_ABLATION' if completed==len(p['jobs']) and all(r['returncode']==0 for r in scoring) else 'CONDITIONING_INCOMPLETE_OR_FAILED',
         'completed_jobs':completed,'planned_jobs':len(p['jobs']),'results':results,'scoring':scoring,'final_test_read':False,'novelty_claim':False,'primary_promoted':False})
    event('CONDITIONING_TERMINAL',completed=completed,planned=len(p['jobs']))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);main(a.parse_args())
