from pathlib import Path
import sys,datetime,psutil
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from panel import *
name='runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0'
job=ROOT/name;old=ROOT.parent/'timexl_numeric_v1'/name
r=read(job/'result.json');baseline=read(old/'result.json')
need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','Incomplete job')
verify(r['artifact_pins']);verify(baseline['artifact_pins'])
need(r['details']['target_scale_floor']==.1 and r['details']['target_floor_applied_on_reload'],'Missing floor receipt')
need(r['details']['checkpoint_reload_max_abs_difference']==0,'Reload mismatch')
p=pd.read_parquet(job/'predictions_with_fallback_required.parquet');b=pd.read_parquet(old/'predictions_with_fallback_required.parquet')
keys=[c for c in p.columns if c!='prediction_log']
pd.testing.assert_frame_equal(p[keys],b[keys],check_exact=True)
eligible=p.sequence_eligible.to_numpy()
need(len(p)==r['all_rows'] and p.original_row_id.is_unique,'Wrong forecast population')
need(np.isfinite(p.loc[eligible,'prediction_log']).all() and p.loc[eligible,'prediction_log'].ge(0).all(),'Invalid predictions')
need(p.loc[~eligible,'prediction_log'].isna().all(),'Fallback contract violated')
full=pd.read_parquet(job/'full_eligible_horizons.parquet')
need(len(full)==r['details']['forecast_series']*HORIZON,'Incomplete horizons')
need(not full.duplicated(['series_index','horizon_hour']).any(),'Duplicate forecast keys')
need(full.groupby('series_index').horizon_hour.nunique().eq(HORIZON).all(),'Short horizon')
selections={k:read(d/'selected_steps.json') for k,d in [('native',old),('floor01',job)]}
curves={k:[json.loads(x) for x in (d/'selection_curve.jsonl').read_text(encoding='utf-8').splitlines()] for k,d in [('native',old),('floor01',job)]}
epochs={k:max(x.get('train_loss_epoch',0.) for x in v) for k,v in curves.items()}
report=dict(status='PASS_FIRST_FLOORED_REAL_JOB_1393_FULL_HORIZONS_MATCHED_POPULATION_AND_RELOAD',
    time=datetime.datetime.now().astimezone().isoformat(),all_rows=len(p),eligible_rows=int(eligible.sum()),
    fallback_rows=int((~eligible).sum()),full_forecast_rows=len(full),real_model_fits=2,
    native_prediction_population_exact=True,checkpoint_reload_max_abs_difference=0.,
    prior_validation_losses={k:v['best_validation_loss'] for k,v in selections.items()},
    selected_steps={k:v['steps'] for k,v in selections.items()},
    maximum_logged_epoch_training_losses=epochs,
    training_loss_warning='Loss scaling and relative window weights differ; lower normalized training loss is not a forecast accuracy claim.',
    validation_warning='Both still select the200step cap; single prior validation case, no outer performance evidence.',
    source_pins={str(p):sha(p) for p in [Path(__file__),job/'result.json',old/'result.json',job/'selected_steps.json',old/'selected_steps.json',job/'selection_curve.jsonl',old/'selection_curve.jsonl']},
    targets_read=False,new_model_fits=0,final_test_read=False,primary_promoted=False)
write(ROOT/'first_completed_job_audit.json',report)
print(json.dumps({k:report[k] for k in ['status','full_forecast_rows','prior_validation_losses','maximum_logged_epoch_training_losses']},ensure_ascii=False))
