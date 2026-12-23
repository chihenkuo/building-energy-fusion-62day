from pipeline import *
import psutil,subprocess,time
def event(state,**kw):
    row={'time':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (HERE/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def run(args):
    need(not (HERE/'events.jsonl').exists(),'Existing attempt; inspect instead of restart');r=load_release(args.sha256);deps={args.gate_pid:args.gate_started,args.hurdle_pid:args.hurdle_started}
    write(HERE/'launch_receipt.json',{'pid':os.getpid(),'create_time':psutil.Process().create_time(),'dependencies':deps,'release_sha256':args.sha256});event('WAITING_FOR_PARENT_GATES_AND_HISTORICAL_HURDLE',dependencies=deps)
    while deps:
        for pid,created in list(deps.items()):
            try:p=psutil.Process(pid);need(abs(p.create_time()-created)<.01,'Dependency PID reused')
            except psutil.NoSuchProcess:del deps[pid]
        if deps:time.sleep(30)
    need(read(PARENT/'gate_scoring_v1/summary.json')['status']=='COMPLETE84_NESTED_LEARNED_MIXTURE_COMPARISON','Parent gate score incomplete');authenticate(r)
    for script,extra in [('pipeline.py',['predict']),('score.py',[])]:
        env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        with (HERE/(script+'.log')).open('x',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'-u',str(HERE/script),*extra,'--sha256',args.sha256],stdout=log,stderr=subprocess.STDOUT,env=env);event('WORKER_STARTED',script=script,worker_pid=p.pid);code=p.wait()
        need(code==0,'Worker failed; preserve all results without retry')
    event('COMPLETE_FIVE_EXPERT_COMPARISON')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);a.add_argument('--gate-pid',type=int,required=True);a.add_argument('--gate-started',type=float,required=True);a.add_argument('--hurdle-pid',type=int,required=True);a.add_argument('--hurdle-started',type=float,required=True);args=a.parse_args()
    try:run(args)
    except Exception as error:event('FAILED_PRESERVE_OUTPUTS',error=repr(error));raise
