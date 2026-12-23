import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse,gc,traceback
import numpy as np
import pyarrow as pa
from common import *

def run(release,digest,origin,output):
    need(sha(release)==digest,'Changed release');p=read(release);verify(p['source_pins'])
    need(origin in ORIGINS,'Only fixed June and August development allowed')
    entry=next(e for e in p['prepared'] if e['origin']==origin)
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    output.mkdir(parents=True,exist_ok=False)
    write(output/'started.json',{'origin':origin,'release_sha256':digest,'outer_targets_read':False})
    data=prepared(entry);choices={};fits=[];predictions=[]
    for phase in ['selector','refit']:
        train=data.roles['inner_fit' if phase=='selector' else 'full_refit']
        evaluate=data.roles['inner_es' if phase=='selector' else 'score_raw']
        for meter in range(4):
            take=train.metadata.meter.eq(meter).to_numpy();test=evaluate.metadata.meter.eq(meter).to_numpy()
            tx,ty=train.features.loc[take],train.target_log[take];vx=evaluate.features.loc[test]
            vy=evaluate.target_log[test] if phase=='selector' else None
            meta=evaluate.metadata.loc[test].reset_index(drop=True);heads={}
            for head in ['occurrence','positive_log']:
                print(origin,phase,meter,head,'train',len(tx),'predict',len(vx),flush=True)
                dest=output/'fits'/f'meter{meter}'/head/phase
                result=estimator.fit_head(head=head,phase=phase,train_features=tx,train_log_target=ty,predict_features=vx,
                     destination=dest,inner_es_log_target=vy,fixed_rounds=choices.get((meter,head)) if phase=='refit' else None)
                fits.append({'meter':meter,'head':head,'phase':phase,'receipt_path':str(dest/'receipt.json'),'receipt_sha256':sha(dest/'receipt.json')})
                if phase=='selector':choices[meter,head]=result['rounds']
                else:heads[head]=result['prediction']
            if phase=='refit':
                frame=meta.copy();frame['prediction_log']=estimator.combine(heads['occurrence'],heads['positive_log'])
                predictions.append({'meter':meter,**storage.save_prediction(frame,meta,output/f'meter{meter}_predictions.parquet')})
                components=meta.copy();components['probability_positive']=heads['occurrence'];components['conditional_positive_log']=heads['positive_log']
                components.to_parquet(output/f'meter{meter}_components.parquet',index=False)
            del tx,ty,vx,vy,heads,result;gc.collect()
    need(len(fits)==16 and len(predictions)==4,'Incomplete origin')
    verify(p['source_pins'])
    write(output/'completion.json',{'status':'COMPLETE_UNCHANGED_HURDLE_ORIGIN','origin':origin,'release_sha256':digest,
       'real_model_fits':16,'outer_targets_read':False,'final_test_read':False,'source_unchanged':True,'fits':fits,
       'round_choices':[{'meter':m,'head':h,'rounds':v} for (m,h),v in choices.items()],
       'predictions':predictions,'artifact_pins':{str(f.resolve()):sha(f) for f in output.rglob('*') if f.is_file()}})
    print('COMPLETE_UNCHANGED_HURDLE_ORIGIN',origin,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--origin',choices=ORIGINS,required=True);a.add_argument('--output',type=Path,required=True);x=a.parse_args()
    try:run(x.release,x.sha256,x.origin,x.output.resolve())
    except Exception as e:
        if x.output.exists():write(x.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
