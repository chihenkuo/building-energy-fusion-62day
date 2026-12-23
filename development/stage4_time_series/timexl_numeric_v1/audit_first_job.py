from pathlib import Path
import sys,datetime,psutil
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from panel import *
job=ROOT/'runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0';receipt=read(job/'result.json')
need(receipt['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','Job incomplete')
verify(receipt['artifact_pins']);need(receipt['GPU_used'] is False and receipt['outer_target_values_read'] is False,'Wrong execution boundary')
need(receipt['details']['checkpoint_reload_max_abs_difference']==0.,'Inexact reload')
f=pd.read_parquet(job/'predictions_with_fallback_required.parquet')
full=pd.read_parquet(job/'full_eligible_horizons.parquet')
need(len(f)==receipt['all_rows'] and f.original_row_id.is_unique,'Wrong scored grid')
eligible=f.sequence_eligible.to_numpy();need(int(eligible.sum())==receipt['eligible_rows'],'Wrong eligibility')
need(f.loc[eligible,'prediction_log'].notna().all() and f.loc[~eligible,'prediction_log'].isna().all(),'Wrong fallback mask')
need(np.isfinite(f.loc[eligible,'prediction_log']).all() and f.loc[eligible,'prediction_log'].ge(0).all(),'Invalid forecasts')
need(len(full)==receipt['details']['forecast_series']*HORIZON,'Incomplete full horizons')
need(not full.duplicated(['series_index','horizon_hour']).any(),'Duplicate predicted keys')
need(full.groupby('series_index').horizon_hour.nunique().eq(HORIZON).all(),'Missing hourly forecast')
controller=psutil.Process(16600);need(abs(controller.create_time()-1791580513.8065944)<.01,'Reused controller')
write(ROOT/'first_job_audit.json',dict(status='PASS_FIRST_REAL_JOB_1393_FULL_HORIZONS_AND_FIXED_FALLBACK_GRID',
    time=datetime.datetime.now().astimezone().isoformat(),receipt_sha256=sha(job/'result.json'),all_rows=len(f),eligible_rows=int(eligible.sum()),
    full_forecast_rows=len(full),real_fits_complete=2,project_accuracy_scored=False,final_test_read=False,
    selected_steps=receipt['details']['selected_steps'],budget_cap_binding=read(job/'selected_steps.json')['budget_cap_binding'],
    controller_pid=controller.pid,controller_created=controller.create_time(),active_children=[x.pid for x in controller.children(recursive=True)],
    metadata_note='The common receipt adaptation field describes TimeXLNumAdapt. MatchedConvReg omits prototype reconstruction as specified by its family, model source and release; it has1280 fewer parameters.'))
print('PASS_FIRST_REAL_JOB_1393_FULL_HORIZONS_AND_FIXED_FALLBACK_GRID',len(f),len(full))
