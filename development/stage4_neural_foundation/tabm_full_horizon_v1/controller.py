"""One CPU2 worker at a time; keep live process intact regardless of wait time."""
from protocol import *
import subprocess,psutil,time
PY=R/'.venv-neural/Scripts/python.exe'
def run(script,*args):
    need(psutil.virtual_memory().available>=8*1024**3,'Insufficient available RAM')
    env=os.environ.copy();env['PYTHONUTF8']='1'
    log=H/(script.replace('.py','')+('_'+args[-1] if args else '')+'.log')
    with log.open('x',encoding='utf8') as f:
        p=subprocess.Popen([str(PY),'-u',str(H/script),*args],stdout=f,stderr=subprocess.STDOUT,env=env)
        event('WORKER_STARTED',script=script,arguments=args,worker_pid=p.pid)
        code=p.wait()
    need(code==0,'Worker failed; outputs preserved: '+script)
def main(digest):
    need(sha(H/'release.json')==digest,'Changed release');verify(read(H/'release.json')['pins'])
    need(not (H/'launch_receipt.json').exists(),'Existing launch; inspect its handle')
    write(H/'launch_receipt.json',{'pid':os.getpid(),'created':psutil.Process().create_time(),'release_sha256':digest,'started':datetime.datetime.now().astimezone().isoformat()})
    run('prepare.py');completed=[]
    for meter in range(4):
        run('worker.py','--meter',str(meter));folder=H/'predictions'/f'meter{meter}'
        receipt=read(folder/'completion.json');need(receipt['status']=='PASS_FULL_HORIZON_PREDICTIONS_AND_7_REPLAYS','Incomplete meter')
        completed.append({'meter':meter,'sha256':sha(folder/'completion.json'),'rows':receipt['rows']})
    write(H/'prediction_completion.json',{'status':'COMPLETE_ALL4_METERS_ALL7_ARMS','release_sha256':digest,'meters':completed,'targets_read':False})
    run('score.py');event('COMPLETE_FULL_HORIZON_STUDY')
if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
