"""Validate the first completed real800-step job against the native200 population."""
from pathlib import Path
import sys,datetime
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from panel import *
rel='runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0'
job=ROOT/rel;old=ROOT.parent/'timexl_numeric_v1'/rel
r=read(job/'result.json');base=read(old/'result.json')
need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING','Incomplete job')
verify(r['artifact_pins']);verify(base['artifact_pins'])
need(not r['outer_target_values_read'] and not r['final_test_read'],'Wrong target boundary')
need(r['details']['checkpoint_reload_max_abs_difference']==0,'Reload mismatch')
need(r['details']['checkpoint_reload_prediction_verified'],'Missing reload verification')
need('target_scale_floor' not in r['details'],'Unexpected floor modification')
p=pd.read_parquet(job/'predictions_with_fallback_required.parquet');b=pd.read_parquet(old/'predictions_with_fallback_required.parquet')
keys=[c for c in p if c!='prediction_log'];pd.testing.assert_frame_equal(p[keys],b[keys],check_exact=True)
mask=p.sequence_eligible.to_numpy();need(len(p)==r['all_rows'] and p.original_row_id.is_unique,'Wrong forecast population')
need(np.isfinite(p.loc[mask,'prediction_log']).all() and p.loc[mask,'prediction_log'].ge(0).all(),'Invalid predictions')
need(p.loc[~mask,'prediction_log'].isna().all(),'Wrong fallback pattern')
full=pd.read_parquet(job/'full_eligible_horizons.parquet')
need(len(full)==r['details']['forecast_series']*HORIZON,'Incomplete horizons')
need(not full.duplicated(['series_index','horizon_hour']).any(),'Duplicate forecast keys')
need(full.groupby('series_index').horizon_hour.nunique().eq(HORIZON).all(),'Short horizon')
def curve(d,name):return [json.loads(x) for x in (d/name).read_text(encoding='utf-8').splitlines() if x.strip()]
a=curve(old,'selection_curve.jsonl');c=curve(job,'selection_curve.jsonl');refit=curve(job,'refit_curve.jsonl')
need(a==c[:len(a)],'Changed original200-step logged prefix')
chosen=read(job/'selected_steps.json');native=read(old/'selected_steps.json')
best=min((x for x in c if x['phase']=='validation' and 'ptl/val_loss' in x),key=lambda x:x['ptl/val_loss'])
need(chosen['steps']==best['step']==r['details']['selected_steps']==800,'Unexpected chosen steps')
need(chosen['best_validation_loss']==best['ptl/val_loss'],'Wrong selected loss')
need(max(x['step'] for x in refit)==800,'Refit did not reach selected steps')
report=dict(status='PASS_FIRST800_REAL_JOB_FULL_HORIZONS_EXACT200_LOG_PREFIX_MATCHED_POPULATION_AND_RELOAD',
    time=datetime.datetime.now().astimezone().isoformat(),scope='Only first mainJuly1meter0 TimeXLNumAdapt job; other47jobs not covered.',
    all_rows=len(p),eligible_rows=int(mask.sum()),fallback_rows=int((~mask).sum()),full_forecast_rows=len(full),forecast_series=r['details']['forecast_series'],
    original200_logged_prefix_exact=True,checkpoint_reload_max_abs_difference=0.,selected_steps=800,
    prior_validation_loss200=native['best_validation_loss'],prior_validation_loss800=chosen['best_validation_loss'],
    source_pins={str(q):sha(q) for q in [Path(__file__),job/'result.json',old/'result.json',job/'selected_steps.json',old/'selected_steps.json',job/'selection_curve.jsonl',old/'selection_curve.jsonl']},
    targets_read=False,new_fits=0,completed_job_real_fits=2,convergence_proven=False,external_accuracy_available=False,primary_promoted=False)
write(ROOT/'first_completed_job_audit.json',report)
print(json.dumps({k:report[k] for k in ['status','all_rows','full_forecast_rows','forecast_series','prior_validation_loss200','prior_validation_loss800']}))
