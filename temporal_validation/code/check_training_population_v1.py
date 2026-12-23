"""Training population fixtures, including the real 300k sampling threshold."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd
import training_population_v1 as tp

H=Path(__file__).resolve().parent


def fixture(dataset, origin, large=False):
    origin=pd.Timestamp(origin)
    streams=448 if large else 3
    count=streams*672
    s=np.repeat(np.arange(streams),672)
    h=np.tile(np.arange(672),streams)
    validation=pd.DataFrame(dict(original_row_id=np.arange(count,dtype='int64'),
        building_id=200+s, meter=np.zeros(count,dtype='int64'),site_id=1+s%3,
        timestamp=origin-pd.Timedelta(hours=672)+pd.to_timedelta(h,unit='h')))
    prior=validation.groupby('building_id').first().reset_index()[tp.META]
    prior['timestamp']=origin-pd.Timedelta(days=35)
    prior['original_row_id']=np.arange(count,count+len(prior),dtype='int64')
    frame=pd.concat([validation,prior],ignore_index=True)[tp.META]
    # Make native values distinguish real zero from missing entries.
    native=np.linspace(0,100,len(frame),dtype='float64')
    native[7]=np.nan
    if dataset=='bdg2017':
        frame.loc[frame.timestamp.dt.year.eq(2017),'original_row_id']+=(1<<48)
    return frame,native


def main():
    checks=[]
    for ds in ['bdg2017','cofactor2021']:
        for month in ['01','04','07','10']:
            outer=('2017' if ds=='bdg2017' else '2021')+'-'+month+'-01'
            origins=[pd.Timestamp(outer)]+[pd.Timestamp(x['origin']) for x in tp.calibration_windows(ds,outer)]
            for origin in origins:
                meta,native=fixture(ds,origin)
                args=dict(dataset=ds,outer_origin=outer,fit_origin=origin,target_unit=tp.UNITS[ds],seed=20261009,
                          validation_cap=300000 if ds=='bdg2017' else None)
                rows,audit=tp.prepare(meta,native,**args)
                assert len(rows)==len(meta)-1 and rows.target_log.eq(0).sum()==1
                assert rows.timestamp.max()<origin
                assert rows.loc[rows.selection_fit,'timestamp'].max()<origin-pd.Timedelta(hours=672)
                assert rows.loc[rows.selection_validation,'timestamp'].min()>=origin-pd.Timedelta(hours=672)
                views=tp.meter_views(rows,0)
                assert set(views['selection_fit'])|set(views['selection_validation'])==set(views['refit'])
                assert all(v['metadata_excluded_rows']==0 for v in audit['roles'].values())
                checks.append(dict(dataset=ds,outer=outer,fit=str(origin),clean_rows=len(rows)))

    meta,native=fixture('bdg2017','2017-01-01',large=True)
    # Add observations excluded by policy and prove they never consume sample slots.
    extra=pd.DataFrame([[999999,1099,0,1,pd.Timestamp('2016-12-20')],
                        [999998,1,0,0,pd.Timestamp('2016-05-19')]],columns=tp.META)
    meta=pd.concat([meta,extra],ignore_index=True);native=np.concatenate([native,[10.,20.]])
    args=dict(dataset='bdg2017',outer_origin='2017-01-01',target_unit=tp.UNITS['bdg2017'],seed=20261009,validation_cap=300000)
    rows,audit=tp.prepare(meta,native,**args)
    assert audit['validation_rows_before_sampling']==448*672-1
    assert audit['validation_rows_after_sampling']==300000
    assert audit['roles']['refit']['metadata_excluded_rows']==2
    assert not rows.original_row_id.isin([999999,999998]).any()
    all_ids=np.sort(meta.loc[meta.timestamp.ge('2016-12-04') & meta.building_id.ne(1099),'original_row_id'].to_numpy())
    all_ids=all_ids[all_ids!=7]
    expected=np.sort(np.random.default_rng(20261009).choice(all_ids,300000,replace=False))
    np.testing.assert_array_equal(rows.loc[rows.selection_validation,'original_row_id'],expected)
    order=np.random.default_rng(51).permutation(len(meta))
    shuffled,_=tp.prepare(meta.iloc[order].reset_index(drop=True),native[order],**args)
    pd.testing.assert_frame_equal(rows,shuffled)
    views=tp.meter_views(rows,0)
    assert len(views['refit'])>len(views['selection_fit'])+len(views['selection_validation'])
    assert set(views['selection_validation'])<=set(views['refit'])

    # Use small fixtures for invalid-input checks.
    meta,native=fixture('bdg2017','2017-01-01')
    rejected=[]
    def bad(name,m=meta,y=native,**kwargs):
        try:tp.prepare(m,y,**dict(args,**kwargs))
        except ValueError:rejected.append(name)
        else:raise AssertionError('Accepted '+name)
    x=meta.copy();x.loc[0,'timestamp']=pd.Timestamp('2017-01-01');bad('future_target',m=x)
    x=meta.copy();x.loc[0,'original_row_id']+=(1<<48);bad('wrong_year_namespace',m=x)
    x=native.copy();x[0]=-1;bad('negative_value',y=x)
    x=native.copy();x[0]=np.inf;bad('infinite_value',y=x)
    bad('wrong_units',target_unit='Wh')
    bad('different_cap',validation_cap=299999)
    bad('undeclared_fit_origin',fit_origin='2016-11-01')
    bad('unbound_seed',seed=None)
    bad('empty_fit_partition',m=meta.loc[meta.timestamp.ge('2016-12-04')],y=native[meta.timestamp.ge('2016-12-04')])
    return dict(status='PASS24_CALENDAR_CASES_COMMON_CLEANING_AND_REAL300K_THRESHOLD',
        checked_at=datetime.now().astimezone().isoformat(),calendar_cases=checks,
        pre_sample_validation_rows=audit['validation_rows_before_sampling'],sampled_rows=300000,
        expected_sample_ids_match=True,excluded_rows_never_sampled=True,shuffled_input_identical=True,
        nonsampled_validation_retained_for_refit=True,rejected_cases=rejected,
        actual_reserved_files_opened=False,model_fits=0,final_release_frozen=False,
        source_pins={n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in
            ['training_population_v1.py',Path(__file__).name,'history_cleaning_v1.py','score_kernel_v2.py','calendar_policy.py']},
        limitation='Synthetic history and native-scale values only; actual source readers and model workers are not yet bound.')


if __name__=='__main__':
    result=main()
    with (H/'training_population_checks_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
