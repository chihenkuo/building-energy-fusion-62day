import os
os.environ['PYTHONUTF8']='1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,argparse,time,subprocess,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *

def freeze():
    check=read(ROOT/'tree_checks_v2/checks.json');need(check['status']=='PASS_MAIN_FEATURE_REPLAY_EXTERNAL_MAPPING_PRIOR_BOUNDARIES_AND_BACKEND_RELOAD','Unchecked tree adapter')
    done=read(ROOT/'preparation_completion_v1.json');pins={str(p):sha(p) for p in [Path(__file__),ROOT/'tree_worker.py',ROOT/'tree_checks_v2/checks.json',ROOT/'preparation_completion_v1.json',HERE/'panel.py']}
    paths=[RESEARCH/'stage3/capacity_search/protocol.json',RESEARCH/'stage3/forward_validation_runner/preparation_adapter.py',RESEARCH/'stage3/forward_validation_runner/forward_core.py',
      RESEARCH/'stage3/forward_validation_plan/weather_context_v2.py',RESEARCH.parent/'weather_train.csv',RESEARCH.parent/'building_metadata.csv']
    ext=RESEARCH/'external_candidates/cu_bems';binding=read(ext/'local_calendar_temperature_v1/release_v1.json')
    paths +=[ext/'local_calendar_temperature_v1/release_v1.json',ext/'feature_adapter.py',ext/'external_estimator.py',Path(binding['contract']),Path(binding['weather'])]
    for p in paths:pins[str(p)]=sha(p)
    jobs=[]
    for case in done['cases']:
        panel=Path(case['panel']);receipt=panel.parent/'receipt.json';pins[str(receipt)]=sha(receipt)
        pins[str(panel/'manifest.json')]=case['panel_manifest_sha256'];pins.update(read(panel/'manifest.json')['artifact_pins'])
        for meter in range(4 if case['dataset']=='main' else 3):jobs.append({'case':str(receipt),'dataset':case['dataset'],'outer_origin':case['outer_origin'],'offset_days':case['offset_days'],'meter':meter})
    need(len(jobs)==48,'Wrong tree count');verify(pins)
    write(ROOT/'tree_release_v1.json',{'status':'FROZEN48_NESTED_LGB127_FORECASTS','jobs':jobs,'pins':pins,
      'worker':str(ROOT/'tree_worker.py'),'python':str(RESEARCH/'.venv-stage2/Scripts/python.exe'),'wall_seconds_per_job':21600,
      'cpu_threads':2,'GPU':False,'boosting_cap':9999,'patience':60,'selector_refit_fits':144,
      'main_refit_seeds':[20261009],'external_refit_seeds':[20261009,20261010,20261011],
      'selection':'Each historical origin uses its own preceding28day early stop and all prior data for refit. No calibration-period or outer-origin labels enter training or round selection.',
      'calibration_population':'Fixed clean ASHRAE history; CU complete-hour observations. Main inner ES samples300k across meters from clean history. This differs from legacy main raw inner-ES population and is disclosed.',
      'outer_targets_read':False,'gate_fits':0})
    print('FROZEN',sha(ROOT/'tree_release_v1.json'),flush=True)

def event(state,**kw):
    row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'tree_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def run(a):
    import psutil
    need(not (ROOT/'tree_events.jsonl').exists(),'Existing tree queue; inspect instead of duplicate')
    release=ROOT/'tree_release_v1.json';need(sha(release)==a.sha256,'Changed release');r=read(release)
    event('WAITING_FOR_HURDLE_HISTORY_CPU',predecessor=a.predecessor)
    while True:
        try:
            p=psutil.Process(a.predecessor);need(abs(p.create_time()-a.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(HERE/'hurdle_history_v1/scoring_v1/completion.json')['status']=='COMPLETE_SIX_ARM_TWO_DATASET_HURDLE_HISTORY_ABLATION','CPU predecessor incomplete')
    verify(r['pins']);dest=ROOT/'tree_runs';dest.mkdir(exist_ok=False);results=[];failures=0
    for job in r['jobs']:
        name=f"{job['dataset']}_{job['outer_origin']}_prior{job['offset_days']}d_meter{job['meter']}";out=dest/name
        event('RUNNING_TREE_JOB',**job);started=time.perf_counter()
        with (dest/(name+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([r['python'],'-u',r['worker'],'--case',job['case'],'--meter',str(job['meter']),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timed_out=False
            try:code=proc.wait(timeout=r['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,check=True);proc.wait(timeout=30);code=proc.returncode;timed_out=True
        status='TIMEOUT' if timed_out else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        item={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-started,'path':str(out)}
        if status=='COMPLETE':item['receipt_sha256']=sha(out/'result.json')
        results.append(item);event('TREE_JOB_TERMINAL',status=status,attempted=len(results));failures=0 if status=='COMPLETE' else failures+1
        if failures>=3:break
    n=sum(x['status']=='COMPLETE' for x in results)
    write(ROOT/'tree_completion_v1.json',{'status':'COMPLETE48_NESTED_LGB127_FORECASTS' if n==48 else 'INCOMPLETE_NESTED_LGB127_FORECASTS',
      'completed_jobs':n,'planned_jobs':48,'results':results,'release_sha256':a.sha256,'calibration_outcomes_read':False,'outer_targets_read':False,'gate_fits':0})
    event('TREE_CALIBRATION_QUEUE_TERMINAL',completed=n)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','run']);a.add_argument('--sha256');a.add_argument('--predecessor',type=int);a.add_argument('--started',type=float);p=a.parse_args()
    if p.action=='freeze':freeze()
    else:run(p)
