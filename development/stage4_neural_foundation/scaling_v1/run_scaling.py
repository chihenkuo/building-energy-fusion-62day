"""User-authorized GPU lane; independent of the existing serial CPU controls."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['PYTHONUTF8']='1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='2'
import sys
import argparse
import subprocess
import time
import datetime
import importlib.metadata as metadata
from pathlib import Path
GPU=Path(__file__).resolve().parent
sys.path.insert(0,str(GPU.parent))
from common import *

def event(state,**kw):
    item={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (GPU/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(item)+'\n')
    print(json.dumps(item),flush=True)

def run(release,digest):
    need(sha(release)==digest,'Changed GPU release');p=read(release)
    need(not (GPU/'runs/run_v1').exists(),'GPU run already exists; no automatic restart')
    event('VERIFYING_FROZEN_GPU_RELEASE');verify(p['pins'])
    for name,version in p['package_versions'].items():need(metadata.version(name)==version,'Changed package:'+name)
    import torch
    need(torch.cuda.is_available(),'CUDA unavailable; no silent CPU fallback')
    need(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 3090','Changed GPU')
    import psutil
    ancestors={os.getpid()}|{x.pid for x in psutil.Process().parents()}
    for proc in psutil.process_iter(['pid','cmdline']):
        if proc.pid not in ancestors:
            cmd=' '.join(proc.info['cmdline'] or [])
            need(not(str(GPU) in cmd and 'scaling_job.py' in cmd),'Existing GPU worker; inspect instead of duplicating')
    root=GPU/'runs/run_v1';root.mkdir(parents=True)
    event('STARTING_GPU_JOBS',gpu=torch.cuda.get_device_name(0),cuda_version=torch.version.cuda,planned_jobs=len(p['jobs']))
    results=[]
    for job in p['jobs']:
        name=f"{job['family']}_n{job['size']}_meter{job['meter']}";out=root/name
        event('RUNNING_GPU_JOB',job=name);started=time.perf_counter()
        with (root/(name+'.log')).open('w',encoding='utf-8') as log:
            worker=subprocess.Popen([sys.executable,'-u',str(GPU/'scaling_job.py'),'--family',job['family'],'--size',str(job['size']),'--meter',str(job['meter']),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
            event('GPU_WORKER_STARTED',job=name,worker_pid=worker.pid)
            timeout=False
            try:code=worker.wait(timeout=p['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(worker.pid),'/T','/F'],capture_output=True,check=True);worker.wait(timeout=30);code=worker.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        r={**job,'status':status,'wall_seconds':time.perf_counter()-started,'path':str(out),'returncode':code}
        if status=='COMPLETE':r['result']=read(out/'result.json');r['result_sha256']=sha(out/'result.json')
        elif (out/'failure.json').exists():r['failure']=read(out/'failure.json')
        results.append(r);event('GPU_JOB_TERMINAL',job=name,result=status,completed_jobs=sum(x['status']=='COMPLETE' for x in results),attempted_jobs=len(results))
    complete=sum(x['status']=='COMPLETE' for x in results)
    write(GPU/'summary.json',{'status':'COMPLETE_GPU_SCALING_SCREEN' if complete==len(results) else 'GPU_SCREEN_FINISHED_WITH_FAILURES','jobs_planned':len(p['jobs']),
        'jobs_completed':complete,'jobs_failed_or_timed_out':len(results)-complete,'results':results,'matched_tree_comparisons':'Separate8job65536row matched CPU tree lane.',
        'scope':'Sampled reused pre-July development only; no full-data ranking, final test or novelty proof.','final_test_read':False,'primary_promoted':False})
    event('GPU_SCREEN_TERMINAL',completed_jobs=complete,attempted_jobs=len(results))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);args=a.parse_args()
    import psutil
    event('WAITING_FOR_EXTERNAL_SEQUENCE_GPU',predecessor=args.predecessor)
    while True:
        try:prior=psutil.Process(args.predecessor);need(abs(prior.create_time()-args.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(RESEARCH/'stage4_time_series/external_v1/scoring_v1/summary.json')['status']=='COMPLETE_EXTERNAL_SEQUENCE_DEVELOPMENT_REPLICATION','Predecessor not normally complete')
    run(args.release,args.sha256)
