"""Read-only follow-up to one verified live conditioning controller."""
from pathlib import Path
import sys,json,time,subprocess,hashlib
import psutil
H=Path(__file__).resolve().parent;TS=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (H/'launch.json').exists(),'Already launched; inspect the live handle'
pins={str(p):sha(p) for p in [H/'analyse.py',H/'combine.py',H/'derivation.json',Path(__file__)]}
parent=psutil.Process(44732);assert abs(parent.create_time()-1791547935.5431175)<.01
(H/'launch.json').write_text(json.dumps({'pid':psutil.Process().pid,'create_time':psutil.Process().create_time(),'parent_pid':parent.pid,'parent_create_time':parent.create_time(),'pins':pins},indent=2),encoding='utf8')
required=[TS/'conditioning_v1/scoring_v1'/arm/f'2016-06-01_{family}'/'summary.json' for arm in ['mask_fill','target_floor','mask_fill_target_floor'] for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']]
print('WAITING_FOR_COMPLETE_JUNE_SCORES',sum(p.exists() for p in required),len(required),flush=True)
while not all(p.exists() for p in required):
    try:
        parent=psutil.Process(44732);assert abs(parent.create_time()-1791547935.5431175)<.01
    except psutil.NoSuchProcess:
        raise RuntimeError('Conditioning process ended without all required scores; preserve outputs')
    time.sleep(30)
for p in required:assert json.loads(p.read_text(encoding='utf8'))['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING'
for p,digest in pins.items():assert sha(Path(p))==digest
for name in ['analyse.py','combine.py']:
    result=subprocess.run([sys.executable,'-u',str(H/name)],check=True)
print('COMPLETE_TWO_ORIGIN_REVIEW',flush=True)
