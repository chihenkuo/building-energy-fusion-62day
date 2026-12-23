import ast,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'tslib_expansion_v1'
families="['ConvTimeNet','TimeMAE_scratch','TimeMAE_SSL','TimeMAE_scratch400']"
def save(name,source):
    with (ROOT/name).open('x',encoding='utf-8') as f:f.write(source)
base=(ROOT.parent/'sequence_models_v2.py').read_text(encoding='utf-8')
node=next(n for n in ast.parse(base).body if isinstance(n,ast.FunctionDef) and n.name=='train_predict')
source=ast.get_source_segment(base,node)
source=source.replace("    selected.fit(df=selection_frame,val_size=HORIZON)","""    if family=='TimeMAE_SSL':
        cutoff=selection_frame.ds.max()+pd.Timedelta(hours=1)-pd.Timedelta(hours=HORIZON)
        pretrain(selected.models[0],selection_frame.loc[selection_frame.ds<cutoff].copy(),cutoff,out/'selector_pretraining.json')
    selected.fit(df=selection_frame,val_size=HORIZON)""")
source=source.replace("    refit.fit(df=refit_frame,val_size=0)","""    if family=='TimeMAE_SSL':
        pretrain(refit.models[0],refit_frame,refit_frame.ds.max()+pd.Timedelta(hours=1),out/'refit_pretraining.json')
    refit.fit(df=refit_frame,val_size=0)""")
source=source.replace("0<steps<=200","0<steps<=(400 if family=='TimeMAE_scratch400' else 200)")
source=source.replace("steps==200","steps==(400 if family=='TimeMAE_scratch400' else 200)")
source=source.replace("'future_covariates':keep[4:]","'future_covariates':[], 'historical_covariates':list(EXOG) if family!='ConvTimeNet' else []")
save('training.py','import gc,json,time\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport torch\nfrom models import *\nfrom panel import need,write\nfrom sequence_models_v2 import fit_eligible_frame\nfrom pretrain import pretrain\n\n'+source+'\n')
source=(OLD/'worker.py').read_text(encoding='utf-8')
source=source.replace('original=base.train_predict','from training import train_predict as original')
source=source.replace("implementation='NeuralForecast3.3 TiDE' if family=='TiDE' else 'Pinned TSLib author network with NeuralForecast training wrapper'","implementation='Pinned ConvTimeNet forecasting network' if family=='ConvTimeNet' else 'Pinned TimeMAE encoder and SSL objectives with regression head; independent EMA teacher fix'")
source=source.replace("'200 selector steps maximum; refit preceding-validation selected step count; single seed'","'400 supervised selector steps maximum' if family=='TimeMAE_scratch400' else '200 supervised selector steps maximum; TimeMAE_SSL additionally200 fixed SSL steps per selector/refit'")
source=source.replace("if family!='TiDE':","if family!='ConvTimeNet':")
source=source.replace('Ten historical calendar/weather variables plus one energy channel; target-channel loss only. Future covariates unused; perturbation invariance checked. No cross-building joint variable axis.','TimeMAE joint eleven-variable patch embedding; regression head predicts energy only. Future exogenous variables unused.')
save('worker.py',source)
for file in ['run.py','score_main.py','score_external.py']:
    source=(OLD/file).read_text(encoding='utf-8').replace("['TimeXer','iTransformer','TimeMixer','TSMixer','TiDE']",families)
    source=source.replace('WAITING_FOR_CONVERGENCE_EXTENSION_GPU','WAITING_FOR_TSLIB_EXPANSION_GPU').replace('convergence_extension_v1/summary_v1.json','tslib_expansion_v1/summary_v1.json')
    source=source.replace('COMPLETE_PRIOR_GATED1000_STEP_CONVERGENCE_COMPARISON','COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON')
    # Retain predecessor status but change this pipeline's completion status.
    source=source.replace("'status':'COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON'","'status':'COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON'")
    source=source.replace("event('COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON')","event('COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON')")
    source=source.replace('120','96').replace("'real_model_fits':240","'real_supervised_model_fits':192,'real_SSL_fits':48")
    source=source.replace('TSLIB_EXPANSION_JOBS','PAPER_MODEL_JOBS').replace('TSLIB_EXPANSION_REPLICATION','PAPER_MODEL_REPLICATION').replace('all seven systems','all six systems')
    save(file,source)
source=(OLD/'check_models.py').read_text(encoding='utf-8')
source=source.replace("if family!='TiDE':","if family!='ConvTimeNet':")
source=source.replace('direct=model.network(torch.cat([x,y],dim=-1),None,None,None)[:,:,-1:]','direct=model.network(torch.cat([x,y],dim=-1)).unsqueeze(-1)')
source=source.replace("    nf=NeuralForecast(models=[model],freq='h');nf.fit(df=frame,val_size=HORIZON)","""    if family=='TimeMAE_SSL':
        from pretrain import pretrain
        clean=frame.loc[frame.ds<dates[-HORIZON]].copy();clean['available_mask']=1.
        pretrain(model,clean,dates[-HORIZON],None,steps=2,device='cpu')
    nf=NeuralForecast(models=[model],freq='h');nf.fit(df=frame,val_size=HORIZON)""")
source=source.replace("invariant==(family!='TiDE')","invariant")
source=source.replace('PASS_FIVE_MODELS_FULL_HORIZON_TRAIN_SAVE_RELOAD','PASS_FOUR_ARMS_FULL_HORIZON_TRAIN_SAVE_RELOAD')
save('check_models.py',source)
