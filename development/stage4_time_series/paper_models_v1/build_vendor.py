from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]/'reference_sources'
records=[]
for name,repo,paths in [
 ('conv_vendor','convtimenet_source_v1',['TSForecasting/models/ConvTimeNet.py','TSForecasting/layers/ConvTimeNet_backbone.py','TSForecasting/layers/Patch_layers.py','TSForecasting/layers/RevIN.py']),
 ('mae_vendor','timemae_source_v1',['model/TimeMAE.py','model/layers.py'])]:
    src=SOURCE/repo
    commit=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    for path in paths:
        original=(src/path).read_bytes();code=original.decode('utf-8').replace('\r\n','\n')
        dest=ROOT/name/Path(path).relative_to('TSForecasting' if name=='conv_vendor' else 'model')
        patches=[]
        if name=='conv_vendor':
            code=code.replace('from layers.','from conv_vendor.layers.')
            patches.append('Isolate import namespace')
            if Path(path).name=='Patch_layers.py':
                code=code.replace("device='cuda:0'","device='cpu'").replace('device="cuda:0"','device="cpu"')
                code=code.replace('torch.zeros((boxes.shape[0], boxes.shape[1], 2)).to(self.device)','boxes.new_zeros((boxes.shape[0], boxes.shape[1], 2))')
                patches.append('Initialize anchor buffer on CPU; temporary grid follows boxes device/dtype; module.to moves buffer normally')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('x',encoding='utf-8') as f:f.write(code)
        records.append({'repository':repo,'commit':commit,'source_path':path,'source_sha256':hashlib.sha256(original).hexdigest(),'vendored_path':str(dest),'vendored_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'patches':patches})
with (ROOT/'vendor_provenance.json').open('x',encoding='utf-8') as f:json.dump({'files':records,'license_note':'No root license file located in these two source snapshots. Local research adaptation; no license inferred or redistribution permission claimed.'},f,indent=2)
