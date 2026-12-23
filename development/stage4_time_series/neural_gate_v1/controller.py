"""One-shot CPU continuation after the existing linear gate pipeline."""
from pipeline import *
import time,subprocess,psutil
def event(state,**kw):
    row={'time':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (HERE/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def run(args):
    need(not (HERE/'events.jsonl').exists(),'Already launched; inspect existing state');r=load_release(args.sha256)
    write(HERE/'launch_receipt.json',{'pid':os.getpid(),'create_time':psutil.Process().create_time(),'parent_pid':args.parent_pid,'parent_started':args.parent_started,'release_sha256':args.sha256})
    event('WAITING_FOR_VERIFIED_LINEAR_GATE_COMPLETION',parent_pid=args.parent_pid,parent_started=args.parent_started)
    while True:
        try:
            p=psutil.Process(args.parent_pid);need(abs(p.create_time()-args.parent_started)<.01,'Parent PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(PARENT/'gate_scoring_v1/summary.json')['status']=='COMPLETE84_NESTED_LEARNED_MIXTURE_COMPARISON','Parent did not complete successfully')
    for script,extra in [('pipeline.py',['predict']),('score.py',[])]:
        with (HERE/(script+'.log')).open('x',encoding='utf8') as log:
            env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            p=subprocess.Popen([sys.executable,'-u',str(HERE/script),*extra,'--sha256',args.sha256],stdout=log,stderr=subprocess.STDOUT,env=env);event('WORKER_STARTED',script=script,worker_pid=p.pid);code=p.wait()
        need(code==0,'Worker failed; preserve outputs without automatic restart')
    event('COMPLETE_NEURAL_GATE_COMPARISON')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);a.add_argument('--parent-pid',type=int,required=True);a.add_argument('--parent-started',type=float,required=True);args=a.parse_args()
    try:run(args)
    except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
