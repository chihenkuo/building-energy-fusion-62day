"""Auditable recovery of failed serialization and unstarted dependent CPU jobs."""
import os,sys,json,hashlib,time,subprocess,argparse,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;NF=ROOT.parent;R=NF.parent
sys.path.insert(0,str(NF))
from common import read,write,sha,verify,need
NEURAL=R/'.venv-neural/Scripts/python.exe';STAGE=R/'.venv-stage2/Scripts/python.exe'
def event(state,**kw):
    row={'time':datetime.datetime.now().astimezone().isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def freeze():
    sources=[Path(__file__),ROOT/'models_v2.py',ROOT/'matched_job.py',ROOT/'scaling_job.py',ROOT/'repair_manifest.json',
      NF/'tree_v1/release_v1.json',NF/'tree_v1/screen_summary_v1.json',NF/'scaling_v1/tree_release_v1.json',
      R/'stage3/hurdle_replication_v1/release_v2.json',R/'external_candidates/cu_bems/hurdle_replication_v1/release_v1.json',
      R/'stage4_time_series/hurdle_history_v1/release_v1.json']
    pins={str(p):sha(p) for p in sources};prior=read(NF/'tree_v1/screen_summary_v1.json')
    good=[x for x in prior['results'] if x['status']=='COMPLETE'];bad=[x for x in prior['results'] if x['status']!='COMPLETE']
    need(len(good)==len(bad)==8 and all(x['family']=='lightgbm' for x in bad),'Unexpected recovery population')
    for x in good:
        p=Path(x['path']);need(sha(p/'result.json')==x['result_sha256'],'Changed success receipt')
        pins[str(p/'result.json')]=x['result_sha256'];pins[str(p/'predictions.parquet')]=x['result']['predictions_sha256']
    for p in sources:
        if p.name.startswith('release') or p.name=='tree_release_v1.json':
            packet=read(p);verify(packet.get('pins',packet.get('source_pins',{})))
    verify(pins);write(ROOT/'release.json',{'status':'FROZEN_VERSIONED_CPU_RECOVERY','pins':pins,'reuse':good,
      'rerun':[{'family':x['family'],'meter':x['meter'],'size':x['size']} for x in bad],
      'policy':'No changed parameters or rerun of successful jobs. Existing failed summaries stay unchanged. New serialization parity required on every LGB job.'})
    print(sha(ROOT/'release.json'),flush=True)
def call(py,script,args,log,timeout=86400):
    env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with log.open('x',encoding='utf-8') as f:
        p=subprocess.Popen([str(py),'-u',str(script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,env=env)
        event('WORKER_STARTED',script=str(script),worker_pid=p.pid,log=str(log))
        try:code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,check=True);p.wait(timeout=30);raise
    need(code==0,f'Worker failed with code {code}: {log}')
def run(digest):
    need(not (ROOT/'events.jsonl').exists(),'Already attempted; inspect existing evidence')
    need(sha(ROOT/'release.json')==digest,'Changed recovery release');r=read(ROOT/'release.json');verify(r['pins'])
    event('START_RECOVERY',release_sha256=digest)
    results=list(r['reuse'])
    for phase,jobs,worker,oldrelease,summary in [
      ('matched',r['rerun'],'matched_job.py',NF/'tree_v1/release_v1.json','matched_summary.json'),
      ('scaling',read(NF/'scaling_v1/tree_release_v1.json')['jobs'],'scaling_job.py',NF/'scaling_v1/tree_release_v1.json','scaling_summary.json')]:
        if phase=='scaling':results=[]
        spec=read(oldrelease);dest=ROOT/phase;dest.mkdir(exist_ok=False)
        for j in jobs:
            name=f"{j['family']}_n{j['size']}_meter{j['meter']}";out=dest/name;t=time.perf_counter()
            call(NEURAL,ROOT/worker,['--family',j['family'],'--size',j['size'],'--meter',j['meter'],'--output',out],dest/(name+'.log'),spec['wall_seconds_per_job'])
            got=read(out/'result.json');need(sha(out/'predictions.parquet')==got['predictions_sha256'],'Prediction mismatch')
            if j['family']=='lightgbm':need(read(out/'serialization_check.json')['reloaded_prediction_parity'],'Missing repair check')
            results.append({**j,'status':'COMPLETE','path':str(out),'result':got,'result_sha256':sha(out/'result.json'),'wall_seconds':time.perf_counter()-t})
            event('TREE_JOB_COMPLETE',phase=phase,job=name)
        write(ROOT/summary,{'status':'COMPLETE_SCREEN','jobs_completed':len(results),'results':results,'release_sha256':digest,'final_test_read':False})
    event('ALL16_RECOVERY_TREE_JOBS_COMPLETE')
    main=R/'stage3/hurdle_replication_v1';release=main/'release_v2.json';d=sha(release);dest=main/'runs/run_v1';dest.mkdir(parents=True,exist_ok=False)
    for origin in ['2016-06-01','2016-08-01']:
        call(STAGE,main/'run_origin.py',['--release',release,'--sha256',d,'--origin',origin,'--output',dest/origin],dest/(origin+'.log'))
        need((dest/origin/'completion.json').exists(),'No main hurdle completion')
    call(STAGE,main/'score_replication.py',['--release',release,'--sha256',d,'--run',dest,'--output',main/'scoring_v1'],dest/'scoring.log')
    need(read(main/'scoring_v1/summary.json')['status']=='COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON','Main hurdle incomplete')
    ext=R/'external_candidates/cu_bems/hurdle_replication_v1';release=ext/'release_v1.json';dest=ext/'runs/run_v1'
    call(STAGE,ext/'run_candidate.py',['--release',release,'--sha256',sha(release),'--output',dest],ROOT/'external_hurdle_predictions.log',172800)
    done=dest/'completion.json'
    call(STAGE,ext/'score_candidate.py',['--completion',done,'--sha256',sha(done),'--output',ext/'scoring_v1'],ROOT/'external_hurdle_scoring.log')
    need(read(ext/'scoring_v1/summary.json')['status']=='COMPLETE_EXTERNAL_HURDLE_REPLICATION','External hurdle incomplete')
    hist=R/'stage4_time_series/hurdle_history_v1';d=sha(hist/'release_v1.json')
    for script in ['run_candidate.py','score_candidate.py']:call(STAGE,hist/script,['--sha256',d],ROOT/(script+'.log'))
    need(read(hist/'scoring_v1/completion.json')['status']=='COMPLETE_SIX_ARM_TWO_DATASET_HURDLE_HISTORY_ABLATION','History blend incomplete')
    write(ROOT/'completion.json',{'status':'COMPLETE_CPU_RECOVERY_AND_UNCHANGED_HURDLE_CHAIN','release_sha256':digest,'final_test_read':False})
    event('COMPLETE_CPU_RECOVERY_AND_UNCHANGED_HURDLE_CHAIN')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:
        try:run(a.sha256)
        except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
