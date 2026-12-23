import sys,time,subprocess,json,hashlib,datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
plan=ROOT/'plan.json';digest=sys.argv[1]
assert hashlib.sha256(plan.read_bytes()).hexdigest()==digest
packet=json.loads(plan.read_text(encoding='utf-8'))
pid=packet['predecessor_pid'];created=packet['predecessor_created']
p=psutil.Process(pid);assert abs(p.create_time()-created)<.01
with (ROOT/'launch.json').open('x',encoding='utf-8') as f:
    json.dump(dict(status='WAITING_FOR_NATIVE_AND_FLOORED_STUDIES',pid=psutil.Process().pid,created=psutil.Process().create_time(),
        predecessor_pid=pid,predecessor_created=created,plan_sha256=digest),f,indent=2)
print('WAITING_FOR_NATIVE_AND_FLOORED_STUDIES',flush=True)
while True:
    try:
        p=psutil.Process(pid)
        if abs(p.create_time()-created)>.01:break
    except psutil.NoSuchProcess:break
    time.sleep(15)
with (ROOT/'report.log').open('x',encoding='utf-8') as log:
    result=subprocess.run([sys.executable,'-u',str(ROOT/'report.py'),digest],stdout=log,stderr=subprocess.STDOUT)
if result.returncode:raise RuntimeError('Report did not complete; inspect preserved report.log')
print('COMPLETE_FLOOR_REVIEW',datetime.datetime.now().astimezone().isoformat(),flush=True)
