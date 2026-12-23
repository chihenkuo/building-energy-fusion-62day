import sys,datetime,py_compile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
WORK=Path(__file__).resolve().parent
need(not (WORK/'release_v1.json').exists(),'Existing frozen release')
need(read(WORK/'native_full_checks_v1.json')['status']=='PASS_SYNTHETIC_CHRONOS2_NATIVE_FULL1488H_FINETUNE','Missing native backend check')
need(read(WORK/'project_input_checks_v1.json')['status']=='PASS12MAIN_FINETUNING_INPUT_BOUNDARIES','Missing real prior-data boundary check')
s=(HERE/'score_sequence_family.py').read_text(encoding='utf-8')
s=s.replace('from panel import *',"import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent))\nfrom panel import *\nWORK=Path(__file__).resolve().parent")
s=s.replace('def score(family,origin,dest):',"def score(family,origin,dest,arm):\n    need(family=='Chronos2','Wrong foundation family');verify(read(WORK/'release_v1.json')['pins'])")
s=s.replace("out=HERE/'runs/run_v2'/f'{origin}_{family}_meter{meter}'", "out=WORK/'runs/run_v1'/arm/f'{origin}_{family}_meter{meter}'")
s=s.replace("verify(r['artifact_pins']);p=out/", "need(r['details']['arm']==arm and r['details']['fine_tuning']==(arm=='full_finetune'),'Wrong adaptation arm');verify(r['artifact_pins']);p=out/")
s=s.replace("'family':family,'origin':origin,'metrics':metrics", "'family':family,'origin':origin,'adaptation_arm':arm,'adaptation_release_sha256':sha(WORK/'release_v1.json'),'metrics':metrics")
s=s.replace("x=a.parse_args();score(x.family,x.origin,x.output)", "a.add_argument('--arm',choices=['expanded_no_update','full_finetune'],required=True);x=a.parse_args();score(x.family,x.origin,x.output,x.arm)")
(WORK/'score_finetuning.py').write_text(s,encoding='utf-8')
for p in WORK.glob('*.py'):py_compile.compile(str(p),doraise=True)
old=read(HERE/'release_v2.json');pins=dict(old['pins'])
for p in list(WORK.glob('*.py'))+[WORK/'native_full_checks_v1.json',WORK/'project_input_checks_v1.json',HERE/'release_v2.json']:
    pins[str(p.resolve())]=sha(p)
# Training code is pinned separately because the original zero-shot release did not exercise it.
import chronos.chronos2.pipeline as pipeline
for name in ['pipeline.py','dataset.py','model.py','preprocess.py','trainer.py']:
    p=Path(pipeline.__file__).parent/name;pins[str(p.resolve())]=sha(p)
import importlib.metadata as md
versions=dict(old['package_versions']);versions.update({name:md.version(name) for name in ['transformers','accelerate']})
jobs=[{'arm':arm,'origin':origin,'meter':meter} for origin in ['2016-07-01','2016-06-01','2016-08-01'] for arm in ['expanded_no_update','full_finetune'] for meter in range(4)]
write(WORK/'release_v1.json',{'status':'FROZEN24CHRONOS2_ADAPTATION_JOBS','created_at':datetime.datetime.now().astimezone().isoformat(),
    'pins':pins,'package_versions':versions,'jobs':jobs,'wall_seconds_per_job':14400,
    'comparison':'Existing native long-horizon zero-shot unrolling vs unchanged weights with output capacity expanded to1488h vs full fine-tuning with the same expanded direct decoding.',
    'fit_count':24,'prediction_only_control_jobs':12,'finetuning_jobs':12,
    'fixed_recipe':{'context':672,'horizon':1488,'selector_max_steps':200,'validation_every_steps':25,'selection_metric':'Native masked quantile loss','refit_steps':'Prior-block minimum','learning_rate':1e-6,'scheduler':'constant','batch_including_covariates':22,'seed':20261009,'float32':True},
    'precision_note':'No bf16,fp16 orTF32. Optional LoRA is not used;peft unavailable and fallback to full must never be mislabeledLoRA.',
    'checkpoint_verification':'Actual project refit checkpoint reloaded;first4eligible streams compared over1488hours before full scoring.',
    'limitations':['Compact single recipe;no comprehensive fine-tuning search.','Existing exposed development origins.','Actual observed future weather conditional.','Model pretraining overlap unresolved.','Project GPU fit not yet exercised;synthetic tiny CPU integration check passed.'],
    'final_test_read':False,'novelty_claim':False,'primary_promoted':False})
print(sha(WORK/'release_v1.json'),flush=True)
