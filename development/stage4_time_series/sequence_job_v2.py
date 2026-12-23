import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
import argparse,time,traceback
import pyarrow as pa
import torch
from panel import *
from sequence_models_v2 import FAMILIES,train_predict,foundation_predict

def run(family,meter,panel_root,out):
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();torch.set_num_threads(2);pa.set_cpu_count(1);pa.set_io_thread_count(1)
    need(torch.cuda.is_available(),'CUDA required');torch.manual_seed(20261009);np.random.seed(20261009)
    manifest=read(panel_root/'manifest.json');verify(manifest['artifact_pins'])
    if family in ['Chronos2','TimesFM3']:pred,details=foundation_predict(family,panel_root,meter,out)
    else:
        frame=training_frame(panel_root,meter);future=future_frame(panel_root,meter)
        pred,details=train_predict(family,frame,future,out)
    pred=pred[['unique_id','ds','prediction_log']].copy()
    pred['series_index']=pred.unique_id.astype('int32');pred['horizon_hour']=((pred.ds-pd.Timestamp(manifest['origin']))/pd.Timedelta(hours=1)).astype('int32')
    need(pred.horizon_hour.between(0,HORIZON-1).all() and not pred.duplicated(['series_index','horizon_hour']).any(),'Bad predicted keys')
    pred.prediction_log=np.maximum(pred.prediction_log.to_numpy(dtype='float64'),0)
    mapping=pd.read_parquet(panel_root/'future_mapping.parquet');mapping=mapping.loc[mapping.meter.eq(meter)].copy()
    catalog=pd.read_parquet(panel_root/'catalog.parquet');eligible=set(catalog.loc[catalog.meter.eq(meter)&catalog.sequence_eligible,'series_index'])
    mapping['sequence_eligible']=mapping.series_index.isin(eligible)
    merged=mapping.merge(pred[['series_index','horizon_hour','prediction_log']],on=['series_index','horizon_hour'],how='left',validate='many_to_one',sort=False)
    need(merged.original_row_id.tolist()==mapping.original_row_id.tolist(),'Forecast merge changed row identity')
    need(merged.loc[merged.sequence_eligible,'prediction_log'].notna().all(),'Eligible rows lack predictions')
    need(merged.loc[~merged.sequence_eligible,'prediction_log'].isna().all(),'Ineligible series got undocumented forecasts')
    merged.to_parquet(out/'predictions_with_fallback_required.parquet',index=False)
    pred.to_parquet(out/'full_eligible_horizons.parquet',index=False)
    write(out/'result.json',{'status':'COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','family':family,'meter':meter,
        'origin':manifest['origin'],'panel_root':str(panel_root),'all_rows':len(merged),'eligible_rows':int(merged.sequence_eligible.sum()),
        'fallback_required_rows':int((~merged.sequence_eligible).sum()),'GPU_used':True,'gpu':torch.cuda.get_device_name(0),
        'wall_seconds':time.perf_counter()-started,'details':details,'outer_target_values_read':False,'final_test_read':False,
        'prediction_sha256':sha(out/'predictions_with_fallback_required.parquet'),
        'artifact_pins':{str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file()},
        'scope':'Full1488hour development forecasts. Missing ineligible rows require fixed existing LGB127 fallback before all-row scoring; accuracy not implied by completion.'})
    print('COMPLETE',family,meter,manifest['origin'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=FAMILIES,required=True);p.add_argument('--meter',type=int,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:run(a.family,a.meter,a.panel,a.output)
    except Exception as e:
        if a.output.exists():write(a.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
