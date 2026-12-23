"""Verify one completed recovery's entire forecast mapping without target values."""
from pathlib import Path
from datetime import datetime
import argparse,json,hashlib
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;TS=H.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))

def run(meter):
    job=H/'runs/full_finetune'/f'2016-07-01_Chronos2_meter{meter}'
    result=read(job/'result.json');receipt=read(job/'recovery_receipt.json')
    assert result['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
    assert result['meter']==meter and result['family']=='Chronos2' and result['details']['arm']=='full_finetune'
    assert pd.Timestamp(result['origin'])==pd.Timestamp('2016-07-01')
    pins={**result['artifact_pins'],**receipt['source_pins']}
    for path,h in pins.items():assert sha(path)==h
    assert sha(job/'predictions_with_fallback_required.parquet')==result['prediction_sha256']
    panel=TS/'prepared_main/2016-07-01';pmanifest=read(panel/'manifest.json')
    for name in ['catalog.parquet','future_mapping.parquet']:
        p=panel/name;assert sha(p)==pmanifest['artifact_pins'][str(p.resolve())];pins[str(p)]=sha(p)
    cat=pd.read_parquet(panel/'catalog.parquet');cat=cat.loc[cat.meter.eq(meter)]
    meta=pd.read_parquet(panel/'future_mapping.parquet');meta=meta.loc[meta.meter.eq(meter)].reset_index(drop=True)
    prediction=pd.read_parquet(job/'predictions_with_fallback_required.parquet')
    pd.testing.assert_frame_equal(prediction[list(meta)],meta)
    eligible=cat.loc[cat.sequence_eligible,'series_index'];mask=prediction.series_index.isin(eligible)
    np.testing.assert_array_equal(prediction.sequence_eligible,mask)
    assert len(prediction)==result['all_rows'] and int(mask.sum())==result['eligible_rows']
    assert int((~mask).sum())==result['fallback_required_rows'] and prediction.loc[~mask,'prediction_log'].isna().all()
    full=pd.read_parquet(job/'full_eligible_horizons.parquet')
    assert len(full)==len(eligible)*1488 and set(full.series_index)==set(eligible)
    assert not full.duplicated(['series_index','horizon_hour']).any()
    np.testing.assert_array_equal(full.unique_id.astype('int64'),full.series_index)
    np.testing.assert_array_equal(full.horizon_hour,((full.ds-pd.Timestamp('2016-07-01'))/pd.Timedelta(hours=1)).astype('int64'))
    assert full.horizon_hour.between(0,1487).all() and full.groupby('series_index').size().eq(1488).all()
    assert np.isfinite(full.prediction_log).all()
    lookup=full.set_index(['series_index','horizon_hour']).prediction_log
    expected=lookup.reindex(pd.MultiIndex.from_frame(prediction.loc[mask,['series_index','horizon_hour']])).to_numpy()
    np.testing.assert_array_equal(prediction.loc[mask,'prediction_log'],np.maximum(expected,0))
    assert receipt['training_updates_during_recovery']==result['details']['training_updates_during_recovery']==0
    assert receipt['horizon']==1488 and receipt['rtol']==receipt['atol']==1e-5
    assert not result['outer_target_values_read'] and not result['final_test_read']
    pins.update({str(job/name):sha(job/name) for name in ['result.json','recovery_receipt.json']})
    report=dict(status='PASS_COMPLETE_RECOVERED_FORECAST_MAPPING_NO_ACCURACY_SCORING',
        checked_at=datetime.now().astimezone().isoformat(),meter=meter,origin='2016-07-01',
        full_forecast_rows=len(full),eligible_streams=len(eligible),mapped_rows=len(prediction),
        mapped_eligible_rows=int(mask.sum()),fallback_required_rows=int((~mask).sum()),
        every_eligible_prediction_join_checked=True,saved_tensor_reload_check_streams=receipt['eval_reload_streams'],
        additional_training_updates=0,original_failure_preserved=True,source_pins=pins,
        source_reload_check_scope='Four streams only; full metadata-to-forecast mapping checked independently here.',
        target_values_read=False,accuracy_scored=False)
    dest=H/'forecast_reviews';dest.mkdir(exist_ok=True)
    with (dest/f'2016-07-01_meter{meter}.json').open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='source_pins'},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--meter',type=int,required=True);a=p.parse_args();run(a.meter)
