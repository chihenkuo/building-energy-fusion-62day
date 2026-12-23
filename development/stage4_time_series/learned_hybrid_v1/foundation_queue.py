import os
os.environ['PYTHONUTF8']='1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,argparse,subprocess,time,datetime,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *

def freeze():
    done=read(ROOT/'preparation_completion_v1.json');check=read(ROOT/'preparation_independent_checks.json')
    need(check['status']=='PASS14_ACTUAL_PREFIX_MASK_GRID_EXOG_AND_LABEL_BOUNDARIES','Unchecked preparation')
    pins={str(p):sha(p) for p in [Path(__file__),ROOT/'preparation_completion_v1.json',ROOT/'preparation_independent_checks.json',HERE/'panel.py',HERE/'sequence_job_v2.py',HERE/'sequence_models_v2.py',HERE/'sequence_models.py']}
    for parent_release in [HERE/'release_v2.json',HERE/'external_v1/release_v1.json']:
        pins[str(parent_release)]=sha(parent_release)
        for p,h in read(parent_release)['pins'].items():
            if str(HERE/'weights') in p:pins[p]=h
    jobs=[]
    for case in done['cases']:
        p=Path(case['panel']);pins[str(p/'manifest.json')]=case['panel_manifest_sha256'];pins.update(read(p/'manifest.json')['artifact_pins'])
        for family in ['Chronos2','TimesFM3']:
            for meter in range(4 if case['dataset']=='main' else 3):
                jobs.append({k:case[k] for k in ['dataset','outer_origin','offset_days','inner_origin','panel']}|{'family':family,'meter':meter})
    need(len(jobs)==96,'Wrong foundation job count');verify(pins)
    versions={k:importlib.metadata.version(k) for k in ['torch','numpy','pandas','chronos-forecasting','transformers']}
    write(ROOT/'foundation_release_v1.json',{'status':'FROZEN96_NESTED_FOUNDATION_FORECAST_JOBS','pins':pins,'jobs':jobs,'versions':versions,
      'worker':str(HERE/'sequence_job_v2.py'),'wall_seconds_per_job':21600,'GPU':'cuda:0 serial','cpu_threads_per_worker':2,
      'training':'Frozen pretrained experts, no local gradient update. Inner expert outcomes withheld from all workers.',
      'scope':'Calibration forecasts only. Completion is not a trained gate, outer evaluation or novelty result.',
      'outer_targets_read':False,'final_test_read':False})
    print('FROZEN',sha(ROOT/'foundation_release_v1.json'),flush=True)

def event(state,**kw):
    row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'foundation_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def run(a):
    import psutil
    need(not (ROOT/'foundation_events.jsonl').exists(),'Controller exists; inspect instead of restart')
    release=ROOT/'foundation_release_v1.json';need(sha(release)==a.sha256,'Changed release');r=read(release)
    event('WAITING_FOR_AUTOTIMES_GPU',predecessor=a.predecessor)
    while True:
        try:
            p=psutil.Process(a.predecessor);need(abs(p.create_time()-a.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(HERE/'autotimes_v1/summary_v1.json')['status']=='COMPLETE_AUTOTIMES_TWO_DATASET_COMPARISON','GPU predecessor incomplete')
    verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed package '+k)
    dest=ROOT/'foundation_runs';dest.mkdir(exist_ok=False);results=[];failures=0
    for job in r['jobs']:
        name=f"{job['dataset']}_{job['outer_origin']}_prior{job['offset_days']}d_{job['family']}_meter{job['meter']}";out=dest/name
        event('RUNNING_INNER_FORECAST',**job);started=time.perf_counter()
        with (dest/(name+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',r['worker'],'--family',job['family'],'--meter',str(job['meter']),'--panel',job['panel'],'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timed_out=False
            try:code=proc.wait(timeout=r['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,check=True);proc.wait(timeout=30);code=proc.returncode;timed_out=True
        status='TIMEOUT' if timed_out else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        result={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-started,'path':str(out)}
        if status=='COMPLETE':result['receipt_sha256']=sha(out/'result.json')
        results.append(result);failures=0 if status=='COMPLETE' else failures+1
        event('INNER_FORECAST_TERMINAL',status=status,completed=sum(x['status']=='COMPLETE' for x in results),attempted=len(results))
        if failures>=3:break
    n=sum(x['status']=='COMPLETE' for x in results)
    write(ROOT/'foundation_completion_v1.json',{'status':'COMPLETE96_NESTED_FOUNDATION_FORECASTS' if n==96 else 'INCOMPLETE_NESTED_FOUNDATION_FORECASTS',
      'completed_jobs':n,'planned_jobs':96,'results':results,'release_sha256':a.sha256,'calibration_outcomes_read':False,'outer_targets_read':False,'gate_fits':0})
    event('FOUNDATION_CALIBRATION_QUEUE_TERMINAL',completed=n)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);p.add_argument('--sha256');p.add_argument('--predecessor',type=int);p.add_argument('--started',type=float);a=p.parse_args()
    if a.action=='freeze':freeze()
    else:run(a)
