"""Score each newly complete four-meter family once while the GPU queue advances."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import argparse,subprocess,sys,time,datetime
import psutil
from panel import *

def main(pid,started):
    root=HERE/'scoring_supervision_v2';root.mkdir(exist_ok=False)
    scorer=HERE/'score_sequence_family.py';scorer_sha=sha(scorer)
    packet=read(HERE/'release_v2.json');planned=list(dict.fromkeys((j['origin'],j['family']) for j in packet['jobs']));attempted={};events=root/'events.jsonl'
    def event(state,**kw):
        row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
        with events.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    event('SCORER_STARTED',gpu_controller_pid=pid,scorer_sha256=scorer_sha)
    while True:
        need(sha(scorer)==scorer_sha,'Scorer changed while running')
        for origin,family in planned:
            key=origin+'_'+family
            if key in attempted:continue
            outputs=[HERE/'runs/run_v2'/f'{origin}_{family}_meter{m}'/'result.json' for m in range(4)]
            if not all(p.exists() for p in outputs):continue
            dest=HERE/'scoring_v2'/key
            if (dest/'summary.json').exists():
                attempted[key]='PREVIOUSLY_COMPLETED';continue
            event('SCORING_COMPLETE_FAMILY',origin=origin,family=family)
            with (root/(key+'.log')).open('w',encoding='utf-8') as log:
                r=subprocess.run([sys.executable,'-u',str(scorer),'--family',family,'--origin',origin,'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'})
            attempted[key]='COMPLETE' if r.returncode==0 else 'FAILED_NO_AUTOMATIC_RETRY'
            event('SCORING_TERMINAL',origin=origin,family=family,result=attempted[key])
        if (HERE/'summary_v2.json').exists():break
        try:alive=abs(psutil.Process(pid).create_time()-started)<.01
        except psutil.NoSuchProcess:alive=False
        if not alive:
            event('GPU_CONTROLLER_EXITED_WITHOUT_SUMMARY');break
        time.sleep(30)
    summaries=[]
    for origin,family in planned:
        p=HERE/'scoring_v2'/f'{origin}_{family}'/'summary.json'
        if p.exists():
            r=read(p);summaries.append({'origin':origin,'family':family,'rmsle':r['metrics']['sequence_plus_fixed_fallback']['rmsle'],
                'baseline_rmsle':r['metrics']['fixed_LGB127']['rmsle'],'relative_gain':r['relative_rmsle_gain_vs_LGB127'],
                'macro_stream_rmsle':r['metrics']['sequence_plus_fixed_fallback']['macro_stream_rmsle'],'path':str(p),'sha256':sha(p)})
    pd.DataFrame(summaries).to_csv(root/'comparison.csv',index=False)
    write(root/'summary.json',{'status':'COMPLETE_ALL_SEQUENCE_DEVELOPMENT_SCORING' if len(summaries)==len(planned) else 'PARTIAL_SEQUENCE_DEVELOPMENT_SCORING',
        'scored_family_origins':len(summaries),'planned_family_origins':len(planned),'attempted':attempted,'scorer_sha256':scorer_sha,
        'summaries':summaries,'final_test_read':False,'primary_promoted':False})
    event('SCORER_FINISHED',scored=len(summaries),planned=len(planned))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--pid',type=int,required=True);a.add_argument('--started',type=float,required=True);x=a.parse_args();main(x.pid,x.started)
