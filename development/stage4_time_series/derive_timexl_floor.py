from pathlib import Path
import hashlib,json,py_compile
TS=Path(__file__).resolve().parent;SRC=TS/'timexl_numeric_v1';DST=TS/'timexl_numeric_floor_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def change(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
assert not DST.exists();DST.mkdir();pins={}
for name in ['models.py','worker.py','sequence_job_cpu.py','run.py','score_main.py','score_external.py','check_models.py']:
    p=SRC/name;pins[str(p)]=sha(p);s=p.read_text(encoding='utf-8')
    if name=='models.py':
        s=change(s,'from neuralforecast.core import MODEL_FILENAME_DICT','from neuralforecast.core import MODEL_FILENAME_DICT\nfrom conditioning_v1.conditioning import TargetFloorNorm')
        anchor="self.network=NumericCore(h,input_size,prototype=family=='TimeXLNumAdapt')"
        s=change(s,anchor,anchor+"\n        self.scaler=TargetFloorNorm(scaler_type='standard',dim=self.scaler.dim,eps=self.scaler.eps)")
    if name=='worker.py':
        s=change(s,'detail.update(future_covariates=[]',"detail.update(target_scale_floor=0.1, target_floor_applied_on_reload=True, future_covariates=[]")
    if name=='check_models.py':
        s=change(s,'m.eval()',"m.eval()\n    need(isinstance(m.scaler,TargetFloorNorm),'Missing constructor floor')")
        s=change(s,"again=loaded.predict(df=frame,futr_df=future)","need(isinstance(loaded.models[0].scaler,TargetFloorNorm),'Floor missing after checkpoint reload')\n        again=loaded.predict(df=frame,futr_df=future)")
    (DST/name).write_text(s,encoding='utf-8')
for p in DST.glob('*.py'):py_compile.compile(str(p),doraise=True)
for p,h in pins.items():assert sha(Path(p))==h
(DST/'derivation.json').write_text(json.dumps(dict(parent_pins=pins,
    change='Reuse existing TargetFloorNorm0.1 in BOTH numerical model constructors, including automatic reconstruction on checkpoint load.',
    unchanged=['200step budget','architecture and parameter counts','seed','optimizer','missing inputs','covariate normalization','target masks','data and scorers'],
    objective_note='Floor changes both normalization and per-window weighting of normalized MSE; not merely floating-point precision.',
    original_files_modified=False),ensure_ascii=False,indent=2),encoding='utf-8')
print(DST)
