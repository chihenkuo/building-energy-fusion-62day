import sys,datetime,py_compile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
ROOT=Path(__file__).resolve().parent
need(not (ROOT/'release_v1.json').exists(),'Already frozen')
def one(text,old,new):
    need(text.count(old)==1,'Source structure changed:'+old);return text.replace(old,new)
source=(HERE/'score_sequence_family.py').read_text(encoding='utf-8')
source=one(source,'from panel import *',"import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent))\nfrom panel import *\nROOT=Path(__file__).resolve().parent")
source=one(source,"FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT','Chronos2','TimesFM3']", "FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']")
source=one(source,'def score(family,origin,dest):', '''def score(family,origin,dest):
    verify(read(ROOT/'release_v1.json')['pins'])
    completion=read(ROOT/'predictions_summary_v1.json')
    need(completion['status']=='COMPLETE_ALL_GATED_EXTENSION_PREDICTIONS','Extension incomplete')
    need(sha(ROOT/'eligibility_v1.json')==completion['eligibility_sha256'],'Changed prior gate')
    gate=read(ROOT/'eligibility_v1.json');verify(gate['source_pins'])
    selected={(x['origin'],x['family'],x['meter']) for x in gate['jobs']}
    for job in completion['results']:
        need(sha(Path(job['path'])/'result.json')==job['result_sha256'],'Changed new receipt')''')
source=one(source,"out=HERE/'runs/run_v2'/f'{origin}_{family}_meter{meter}';r=read(out/'result.json')", "extended=(origin,family,meter) in selected\n        out=(ROOT/'runs/run_v1' if extended else HERE/'runs/run_v2')/f'{origin}_{family}_meter{meter}';r=read(out/'result.json')\n        if extended:need(r['details']['selector_max_steps']==1000 and r['details']['checkpoint_reload_prediction_verified'],'Wrong extension recipe')")
source=one(source,"'origin':origin,'metrics':metrics", "'origin':origin,'strategy':'Prior-validation-gated1000step budget','extended_meters':[m for m in range(4) if (origin,family,m) in selected],'metrics':metrics")
(ROOT/'score.py').write_text(source,encoding='utf-8')
check=read(ROOT/'backend_checks_v1.json');need(check['status']=='PASS_BEYOND200_FULL_HORIZON_SELECTOR_REFIT_RELOAD','Backend check failed');verify(check['source_pins'])
old=read(HERE/'release_v2.json');pins=dict(old['pins'])
for path in list(ROOT.glob('*.py'))+[ROOT/'backend_checks_v1.json',HERE/'release_v2.json',HERE/'score_sequence_family.py',HERE/'additional_sequence_v1/release_v1.json']:
    pins[str(path.resolve())]=sha(path)
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
verify(pins)
write(ROOT/'release_v1.json',{'status':'FROZEN_PRIOR_GATED1000_STEP_CONVERGENCE_PROTOCOL','pins':pins,'package_versions':old['package_versions'],
    'created_at':datetime.datetime.now().astimezone().isoformat(),'wall_seconds_per_job':14400,
    'gate':'For each of72 main neural jobs, extend if prior selector final executed step equals200, regardless of best step or outer accuracy. Freeze full eligibility before any new fits.',
    'new_budget':1000,'unchanged':'Architecture,learning rate,LR schedule,seed,batches,window stride,early-stop patience,context,horizon,prior-validation interval and missing-value recipe.',
    'fitting':'Rerun capped selectors from scratch with same seed; select using only prior validation; refit chosen step count. Reuse originals that already early-stopped.',
    'scoring_gate':'All gated predictions before any new strategy scores; report all six families and all three origins.',
    'motivation':'Seven of60 observed completed neural jobs selected the200step cap. Complete72job cap roster not yet available when protocol frozen.',
    'limitations':['Adaptive development diagnostic; not new architecture or novelty.','1000steps can still be insufficient; record remaining capped fits.','Main-only convergence check; any preferred extended method still needs external replication.'],
    'final_test_read':False,'novelty_claim':False})
print(sha(ROOT/'release_v1.json'),flush=True)
