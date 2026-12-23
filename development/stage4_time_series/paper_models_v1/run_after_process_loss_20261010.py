import os
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONUTF8='1')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,argparse,time,subprocess,datetime,importlib.metadata as metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
ROOT=Path(__file__).resolve().parent

def event(state,**kw):
    row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def main(args):
    import psutil
    need(sha(args.release)==args.sha256,'Changed release');r=read(args.release)
    need(sha(ROOT/'events.jsonl')=='49d50ccbd059fa74cc855d9a66cdd8db4b2e37b5cf7cdf74703f2ceab24ebad3','Original wait log changed; review before continuation')
    need(not (ROOT/'runs').exists() and not (ROOT/'summary_v1.json').exists(),'Downstream already started')
    event('WAITING_FOR_TSLIB_EXPANSION_GPU',predecessor=args.predecessor)
    while True:
        try:
            prior=psutil.Process(args.predecessor)
            need(abs(prior.create_time()-args.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(HERE/'tslib_expansion_v1/summary_v1.json')['status']=='COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON','GPU predecessor incomplete')
    verify(r['pins'])
    for key,value in r['package_versions'].items():need(metadata.version(key)==value,'Changed package:'+key)
    dest=ROOT/'runs/run_v1';dest.mkdir(parents=True,exist_ok=False);results=[];failures=0
    for job in r['jobs']:
        dataset,origin,family,meter=(job[k] for k in ['dataset','origin','family','meter'])
        name=f'{origin}_{family}_meter{meter}';out=dest/dataset/name;out.parent.mkdir(exist_ok=True)
        panel=HERE/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin
        start=time.perf_counter();event('RUNNING_JOB',**job)
        with (out.parent/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'worker.py'),'--family',family,'--meter',str(meter),'--panel',str(panel),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',worker_pid=proc.pid,**job);timeout=False
            try:code=proc.wait(timeout=r['wall_seconds_per_job'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);code=proc.returncode;timeout=True
        status='TIMEOUT_RESOURCE_LIMIT' if timeout else 'COMPLETE' if code==0 and (out/'result.json').exists() else 'FAILED'
        item={**job,'status':status,'returncode':code,'seconds':time.perf_counter()-start,'path':str(out)}
        if status=='COMPLETE':
            receipt=read(out/'result.json');need(receipt['details']['checkpoint_reload_prediction_verified'],'Unverified checkpoint')
            item['result_sha256']=sha(out/'result.json')
        results.append(item);event('JOB_TERMINAL',status=status,attempted=len(results),**job)
        failures=0 if status=='COMPLETE' else failures+1
        if failures>=3:event('STOPPING_FOR_IMPLEMENTATION_REVIEW');break
    n=sum(x['status']=='COMPLETE' for x in results)
    write(ROOT/'predictions_summary_v1.json',{'status':'COMPLETE96_PAPER_MODEL_JOBS' if n==96 else 'INCOMPLETE_PAPER_MODEL_JOBS','completed_jobs':n,'planned_jobs':96,'results':results,'release_sha256':args.sha256,'outer_targets_read':False})
    if n!=96:return
    verify(r['pins']);scores=[]
    for origin in ['2016-06-01','2016-07-01','2016-08-01']:
        for family in ['ConvTimeNet','TimeMAE_scratch','TimeMAE_SSL','TimeMAE_scratch400']:
            out=ROOT/'main_scoring_v1'/f'{origin}_{family}';out.parent.mkdir(exist_ok=True)
            with (out.parent/(out.name+'.log')).open('w',encoding='utf-8') as log:
                p=subprocess.run([sys.executable,str(ROOT/'score_main.py'),'--family',family,'--origin',origin,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
            need(p.returncode==0,'Main scorer failed; inspect');scores.append(str(out/'summary.json'))
    with (ROOT/'external_scoring_v1.log').open('w',encoding='utf-8') as log:
        p=subprocess.run([sys.executable,str(ROOT/'score_external.py')],stdout=log,stderr=subprocess.STDOUT)
    need(p.returncode==0,'External scorer failed; inspect');scores.append(str(ROOT/'external_scoring_v1/summary.json'))
    write(ROOT/'summary_v1.json',{'status':'COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON','completed_jobs':96,'real_supervised_model_fits':192,'real_SSL_fits':48,
        'score_pins':{p:sha(p) for p in scores},'release_sha256':args.sha256,'final_test_read':False,'primary_promoted':False,'novelty_claim':False})
    event('COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True)
    a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);main(a.parse_args())
