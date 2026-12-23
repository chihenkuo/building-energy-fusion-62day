import sys,datetime
from pathlib import Path
EXT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXT.parent))
from panel import *
main=HERE/'release_v2.json';need(sha(main)=='c7c847ba99981295c73f42f47d524184a519edafebaadf51622599ce48a4bde7','Changed main release')
need(read(EXT/'preparation_checks.json')['status']=='PASS_FOUR_EXTERNAL_SEQUENCE_PANELS','Unchecked external panels')
packet=read(main);packet['pins'][str(main.resolve())]=sha(main)
for p in EXT.glob('*.py'):packet['pins'][str(p.resolve())]=sha(p)
for name in ['stream_identity_mapping.csv','preparation_checks.json','preparation_summary.json']:
    p=EXT/name;packet['pins'][str(p.resolve())]=sha(p)
for p in (EXT/'prepared').glob('*/manifest.json'):
    packet['pins'][str(p.resolve())]=sha(p);packet['pins'].update(read(p)['artifact_pins'])
    for name in ['dataset_semantics.json','historical_access.json']:
        q=p.parent/name;packet['pins'][str(q.resolve())]=sha(q)
packet['status']='FROZEN_96_EXTERNAL_SEQUENCE_JOB_REPLICATION'
packet['created_at']=datetime.datetime.now().astimezone().isoformat()
packet['jobs']=[{'origin':o,'family':f,'meter':m} for o in ['2019-01-01','2019-04-01','2019-07-01','2019-10-01'] for f in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT','Chronos2','TimesFM3'] for m in range(3)]
packet['external_semantics']='One Thai office building,120submeters,AC/Light/Plug; method refitted per external prior history, not cross-dataset weight transfer. Missing future targets never enter fitting.'
packet['scoring']='All complete60minute hours, use same existing LGB127 predictions only for predeclared sequence-ineligible streams. Also compare existing seasonal reference.'
packet['requirement']='Do not call models novel or claim SOTA from baseline replication.'
p=EXT/'release_v1.json';write(p,packet);print(sha(p),len(packet['jobs']),flush=True)
