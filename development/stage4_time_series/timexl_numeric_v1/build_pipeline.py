"""Derive CPU workers/scorers without modifying established experiment sources."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;OLD=TS/'tslib_expansion_v1'
sys.path.insert(0,str(TS))
from panel import *
records=[]
def derive(source,target,replacements):
    text=source.read_text(encoding='utf8')
    for a,b in replacements:
        need(a in text,'Missing derivation anchor '+a);text=text.replace(a,b)
    (ROOT/target).write_text(text,encoding='utf8')
    records.append(dict(source=str(source),source_sha256=sha(source),target=target,replacements=replacements))

derive(TS/'sequence_job_v2.py','sequence_job_cpu.py',[
 ("CUDA_VISIBLE_DEVICES='0'","CUDA_VISIBLE_DEVICES='-1'"),
 ("need(torch.cuda.is_available(),'CUDA required');","need(not torch.cuda.is_available(),'CPU isolation failed');"),
 ("'GPU_used':True,'gpu':torch.cuda.get_device_name(0)","'GPU_used':False,'gpu':None"),
])
source=(OLD/'worker.py').read_text(encoding='utf8')
start=source.index("        if family!='TiDE':")
end=source.index('        return pred,detail',start)
oldblock=source[start:end]
derive(OLD/'worker.py','worker.py',[
 ("CUDA_VISIBLE_DEVICES='0'","CUDA_VISIBLE_DEVICES='-1'"),
 ('import sequence_job_v2 as worker','import sequence_job_cpu as worker'),
 ("accelerator='gpu'","accelerator='cpu'"),
 ("implementation='NeuralForecast3.3 TiDE' if family=='TiDE' else 'Pinned TSLib author network with NeuralForecast training wrapper'",
  "implementation='TimeXL-inspired numeric regression adaptation' if family=='TimeXLNumAdapt' else 'Matched CNN regression control'"),
 (oldblock,"        detail.update(future_covariates=[],historical_covariates=list(EXOG),full_TimeXL_reproduction=False,\n            text_used=False,LLM_used=False,prototype_regularizers=False,prototype_projection=False,\n            exogenous_contract='Historical EXOG10 plus energy, target-channel masked MSE; no future covariates.',\n            adaptation='Author tanh convolutions4/8, channels32;20 non-class-associated prototypes per kernel; normalized Gaussian reconstruction;24 time bins; nonnegative softplus linear head. MSE only; no multimodal or LLM stages.')\n"),
])
families="['TimeXLNumAdapt','MatchedConvReg']"
for filename in ['score_main.py','score_external.py']:
    derive(OLD/filename,filename,[
        ("['TimeXer','iTransformer','TimeMixer','TSMixer','TiDE']",families),
        ('120','48'),('TSLIB_EXPANSION','TIMEXL_NUMERIC_COMPONENT'),
    ]+([('TSLib expansion','TimeXL numeric component')] if filename=='score_external.py' else []))
source=(OLD/'run.py').read_text(encoding='utf8')
start=source.index("    event('WAITING_FOR_CONVERGENCE_EXTENSION_GPU'")
end=source.index("    verify(r['pins'])",start)
derive(OLD/'run.py','run.py',[
    ("CUDA_VISIBLE_DEVICES='0'","CUDA_VISIBLE_DEVICES='-1'"),
    (source[start:end],"    event('STARTING_INDEPENDENT_CPU_NUMERIC_COMPONENT_EXPERIMENT')\n"),
    ("['TimeXer','iTransformer','TimeMixer','TSMixer','TiDE']",families),
    ('120','48'),('240','96'),('TSLIB_EXPANSION','TIMEXL_NUMERIC_COMPONENT'),
    ('FIVE_TSLIB_MODELS','TWO_TIMEXL_NUMERIC_COMPONENTS'),
    ("    a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);main(a.parse_args())","    main(a.parse_args())"),
])
write(ROOT/'pipeline_derivation.json',dict(records=records,unchanged_target_decoders=True,parent_sources_modified=False))
