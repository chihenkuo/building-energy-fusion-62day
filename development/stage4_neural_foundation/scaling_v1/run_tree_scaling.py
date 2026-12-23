"""Bounded serial subprocesses; all failures retained, no automatic test access."""
import os
import argparse
import datetime
import importlib.metadata as metadata
import subprocess
import sys
import time
from pathlib import Path
TREE=Path(__file__).resolve().parent
sys.path.insert(0,str(TREE.parent))
from common import *

def lane_ready():
    import psutil
    own=psutil.Process();excluded={own.pid}|{p.pid for p in own.parents()}
    markers=['run_forward.py','run_external.py','run_control.py','run_ablation.py','run_candidate.py','run_job.py','check_training.py']
    busy=[]
    for p in psutil.process_iter(['pid','cmdline','name']):
        try:
            text=' '.join(p.info['cmdline'] or [])
            if p.pid not in excluded and 'python' in (p.info['name'] or '').lower() and str(RESEARCH) in text and any(s in text for s in markers):busy.append(p.pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    need(not busy,'Project fitting lane occupied: '+str(busy))

def main(release,digest):
    need(sha(release)==digest,'Changed release');packet=read(release);verify(packet['pins'])
    for name,version in packet['package_versions'].items():need(metadata.version(name)==version,'Changed environment: '+name)
    prev=RESEARCH/'external_candidates/cu_bems/local_calendar_temperature_v1/supervision_v1/events.jsonl'
    last=read_last(prev);need(last['state']=='COMPLETE_EXTERNAL_LOCAL_BASELINE','Predecessor incomplete or failed')
    need(read(HERE/'tree_v1/screen_summary_v1.json')['status']=='COMPLETE_SCREEN','Original16matched trees not completed')
    lane_ready()
    work=TREE/'tree_supervision_v1';need(not (TREE/'tree_runs/run_v1').exists(),'Never restart over an existing run')
    root=TREE/'tree_runs/run_v1';root.mkdir(parents=True)
    env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    results=[]
    for job in packet['jobs']:
        name=f"{job['family']}_n{job['size']}_meter{job['meter']}";out=root/name
        print('RUNNING',name,flush=True);started=time.perf_counter()
        with (root/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(TREE/'tree_scaling_job.py'),'--family',job['family'],'--meter',str(job['meter']),'--size',str(job['size']),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,env=env)
            timed_out=False
            try:code=proc.wait(timeout=packet['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                # Kill only this still-owned subprocess tree, never unrelated project jobs.
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,check=True);proc.wait(timeout=30);code=proc.returncode;timed_out=True
        status='TIMEOUT_RESOURCE_LIMIT' if timed_out else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        entry={**job,'status':status,'wall_seconds':time.perf_counter()-started,'returncode':code,'path':str(out)}
        if status=='COMPLETE':entry['result']=read(out/'result.json');entry['result_sha256']=sha(out/'result.json')
        elif (out/'failure.json').exists():entry['failure']=read(out/'failure.json')
        results.append(entry)
        with (work/'job_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({k:v for k,v in entry.items() if k not in ['result','failure']})+'\n')
        print(status,name,flush=True)
    complete=sum(r['status']=='COMPLETE' for r in results)
    write(TREE/'tree_summary_v1.json',{'status':'COMPLETE_SCREEN' if complete==len(results) else 'SCREEN_FINISHED_WITH_FAILURES',
        'jobs_planned':len(packet['jobs']),'jobs_completed':complete,'jobs_failed_or_timed_out':len(results)-complete,
        'results':results,'scope':'Reused pre-July sampled development only; no full-data or independent external-validation result.',
        'final_test_read':False,'primary_promoted':False})

def read_last(p):return json.loads(Path(p).read_text(encoding='utf-8-sig').strip().splitlines()[-1])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);args=a.parse_args();main(args.release,args.sha256)
