import os
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONUTF8='1')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,argparse,time,subprocess,datetime,importlib.metadata as metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from select_jobs import select_jobs
ROOT=Path(__file__).resolve().parent

def event(state,**kw):
    row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def main(args):
    import psutil
    need(sha(args.release)==args.sha256,'Changed release');r=read(args.release)
    need(sha(ROOT/'events.jsonl')=='55bf2a00ceecc3c8fbfb7ba16d0287436294a7ffe115d067f5939b9e444d6084','Original wait log changed; review before continuation')
    need(not (ROOT/'runs').exists() and not (ROOT/'summary_v1.json').exists(),'Downstream already started')
    event('WAITING_FOR_XLSTM_TIMESNET_GPU',predecessor=args.predecessor)
    while True:
        try:prior=psutil.Process(args.predecessor);need(abs(prior.create_time()-args.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(HERE/'additional_sequence_v1/summary_v1.json')['status']=='COMPLETE_XLSTM_TIMESNET_TWO_DATASET_COMPARISON','Predecessor incomplete')
    verify(r['pins'])
    for key,value in r['package_versions'].items():need(metadata.version(key)==value,'Changed package:'+key)
    gate=select_jobs();gate['release_sha256']=args.sha256;write(ROOT/'eligibility_v1.json',gate)
    event('PRIOR_VALIDATION_GATE_COMPLETE',selected_jobs=len(gate['jobs']),all_neural_jobs=72)
    dest=ROOT/'runs/run_v1';dest.mkdir(parents=True,exist_ok=False);results=[];failures=0
    for job in gate['jobs']:
        origin,family,meter=(job[k] for k in ['origin','family','meter']);name=f'{origin}_{family}_meter{meter}'
        out=dest/name;start=time.perf_counter();event('RUNNING_EXTENDED_JOB',**job)
        with (dest/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'worker.py'),'--family',family,'--meter',str(meter),'--panel',str(HERE/'prepared_main'/origin),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timeout=False
            try:code=proc.wait(timeout=r['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);code=proc.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        item={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-start,'path':str(out)}
        if status=='COMPLETE':item['result_sha256']=sha(out/'result.json')
        results.append(item);event('JOB_TERMINAL',status=status,attempted=len(results),**job)
        failures=0 if status=='COMPLETE' else failures+1
        if failures>=3:event('STOPPING_FOR_IMPLEMENTATION_REVIEW');break
    n=sum(x['status']=='COMPLETE' for x in results)
    write(ROOT/'predictions_summary_v1.json',{'status':'COMPLETE_ALL_GATED_EXTENSION_PREDICTIONS' if n==len(gate['jobs']) else 'INCOMPLETE_EXTENSION',
        'planned_jobs':len(gate['jobs']),'completed_jobs':n,'results':results,'eligibility_sha256':sha(ROOT/'eligibility_v1.json'),
        'release_sha256':args.sha256,'outer_targets_read':False,'reused_early_stopped_jobs':72-len(gate['jobs'])})
    if n!=len(gate['jobs']):return
    scores=[]
    for origin in ['2016-06-01','2016-07-01','2016-08-01']:
        for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']:
            out=ROOT/'scoring_v1'/f'{origin}_{family}';out.parent.mkdir(exist_ok=True)
            with (out.parent/(out.name+'.log')).open('w',encoding='utf-8') as log:
                p=subprocess.run([sys.executable,str(ROOT/'score.py'),'--family',family,'--origin',origin,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            need(p.returncode==0,'Scoring failed; inspect');scores.append(str(out/'summary.json'))
    write(ROOT/'summary_v1.json',{'status':'COMPLETE_PRIOR_GATED1000_STEP_CONVERGENCE_COMPARISON','extended_jobs':n,'real_new_model_fits':2*n,
        'score_pins':{p:sha(p) for p in scores},'release_sha256':args.sha256,'final_test_read':False,'primary_promoted':False,'novelty_claim':False,
        'scope':'All72 main neural outputs compared; extend only prior selectors reaching200steps, reuse earlier-stopped outputs. No external replication in this extension.'})
    event('COMPLETE_PRIOR_GATED1000_STEP_CONVERGENCE_COMPARISON',extended_jobs=n)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True)
    a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);main(a.parse_args())
