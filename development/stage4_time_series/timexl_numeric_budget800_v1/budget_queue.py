"""Wait for the verified original CPU experiment, then run the frozen extension."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONUTF8='1')
import sys, time, json, argparse, subprocess, hashlib
from pathlib import Path
from datetime import datetime, timezone
import psutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def event(state,**kw):
    row=dict(time=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'queue_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);args=a.parse_args()
release=ROOT/'release_v1.json';assert sha(release)==args.sha256
r=read(release)
for p,h in r['pins'].items():assert sha(Path(p))==h,p
assert not (ROOT/'queue_events.jsonl').exists()
pid=r['predecessor_pid'];created=r['predecessor_created']
p=psutil.Process(pid);assert abs(p.create_time()-created)<.01,'Predecessor identity mismatch'
event('WAITING_FOR_ORIGINAL48_JOBS_AND_SCORING',predecessor_pid=pid,predecessor_created=created)
while True:
    try:
        p=psutil.Process(pid)
        if abs(p.create_time()-created)>.01:break
    except psutil.NoSuchProcess:break
    time.sleep(15)
summary=ROOT.parent/'timexl_numeric_v1/summary_v1.json'
if not summary.exists() or read(summary).get('status')!='COMPLETE_TWO_TIMEXL_NUMERIC_COMPONENTS_TWO_DATASET_COMPARISON':
    event('STOPPED_PREDECESSOR_NOT_COMPLETE');sys.exit(2)
event('STARTING_PAIRED800_STEP_BUDGET_STUDY',predecessor_summary_sha256=sha(summary))
with (ROOT/'controller.log').open('x',encoding='utf-8') as log:
    child=subprocess.Popen([sys.executable,'-u',str(ROOT/'run.py'),'--release',str(release),'--sha256',args.sha256],stdout=log,stderr=subprocess.STDOUT)
    event('CONTROLLER_STARTED',child_pid=child.pid,child_created=psutil.Process(child.pid).create_time())
    code=child.wait()
event('CONTROLLER_TERMINAL',returncode=code)
sys.exit(code)
