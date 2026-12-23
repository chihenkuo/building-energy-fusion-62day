"""Separate frozen covariate-only addition; never changes the main diagnostic."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='2'
import sys
sys.dont_write_bytecode=True
import json
import hashlib
import argparse
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)

HERE=Path(__file__).resolve().parent
PREPARED=HERE.parent/'rank1_comparator/prepared_v1'
FOCUS=['air_temperature','dew_temperature','air_temperature_mean_lag7','air_temperature_mean_lag73']
META=['original_row_id','building_id','meter','site_id','timestamp']
STATUSES=['missing_dev','unassessable_fit','below_min','within_minmax','above_max']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def classify(values,lower,upper,has_fit):
    x=np.asarray(values,dtype='float64');lo=np.asarray(lower,dtype='float64');hi=np.asarray(upper,dtype='float64')
    known=np.asarray(has_fit,dtype=bool)
    assert x.shape==lo.shape==hi.shape==known.shape and not np.isinf(x).any()
    finite=np.isfinite(x)
    assert np.isfinite(lo[known]).all() and np.isfinite(hi[known]).all() and (lo[known]<=hi[known]).all()
    code=np.zeros(len(x),dtype='int8')
    code[finite&~known]=1
    assess=finite&known
    code[assess]=3
    code[assess&(x<lo)]=2
    code[assess&(x>hi)]=4
    # Five disjoint classes, inclusive equality at both limits, no global bounds.
    assert np.array_equal(code==0,~finite)
    assert np.array_equal(code==1,finite&~known)
    assert np.array_equal(code==2,assess&(x<lo))
    assert np.array_equal(code==3,assess&(x>=lo)&(x<=hi))
    assert np.array_equal(code==4,assess&(x>hi))
    return code


def projected_read(path,kind,log):
    if kind not in ['rows','features'] or path.parent.resolve()!=PREPARED.resolve() or path.name not in {
        f'dev_meter{m}_{kind}.parquet' for m in range(4)}:raise ValueError('Input outside fixed dev projection allowlist')
    columns=META if kind=='rows' else ['site_id']+FOCUS
    table=pq.read_table(path,columns=columns,use_threads=False)
    assert table.column_names==columns
    log.append(dict(path=str(path),columns=columns,rows=table.num_rows))
    return table.to_pandas(use_threads=False)


def synthetic():
    x=[np.nan,-1,0,10,11,3,4,np.nan]
    known=[True]*5+[False]*3
    codes=classify(x,[0]*5+[np.nan]*3,[10]*5+[np.nan]*3,known)
    np.testing.assert_array_equal(codes,[0,2,3,3,4,1,1,0])
    try:projected_read(Path('nonexistent/dev_predictions.parquet'),'features',[])
    except ValueError:pass
    else:raise AssertionError('Unapproved read was allowed')
    return dict(status='PASS_SYNTHETIC_ONLY',all_five_statuses=True,closed_minmax_interval=True,
                missing_precedes_unassessable=True,direction_checks=True,forbidden_path_rejected_before_open=True,
                actual_data_reads=False)


def freeze():
    path=HERE/'mask_freeze_v1.json';assert not path.exists()
    syn=synthetic();dump(HERE/'mask_synthetic_checks.json',syn)
    base=read(HERE/'freeze.json')
    sources={str(p.resolve()):sha(p) for p in [Path(__file__),HERE/'mask_synthetic_checks.json',
        HERE/'run_v1/manifest.json',HERE/'run_v1/support_by_group.csv',HERE/'run_v1/checks.json',HERE/'freeze.json']}
    for name,digest in base['prepared_files_expected_sha256'].items():
        if name.startswith('dev_meter'):sources[str((PREPARED/name).resolve())]=digest
    spec=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sources,
        bound_source='prediction_rows,site_meter rows of frozen support_by_group.csv',
        focus_features=FOCUS,statuses=STATUSES,expected_rows=3460272,
        missing_precedence=True,comparison='strict <minimum / >maximum, equality within',
        row_columns=META,feature_columns=['site_id']+FOCUS,
        output_columns=['original_row_id']+[c+'_support_status' for c in FOCUS],
        no_targets_gte_predictions_or_models=True)
    dump(path,spec)
    print('Mask specification and synthetic checks frozen before projected reads',flush=True)


def verify(frozen):
    for path,h in frozen['source_sha256'].items():assert sha(path)==h,path


def run():
    frozen=read(HERE/'mask_freeze_v1.json');dest=HERE/'row_masks_v1';assert not dest.exists()
    verify(frozen);dest.mkdir()
    bounds=pd.read_csv(HERE/'run_v1/support_by_group.csv')
    bounds=bounds.loc[bounds.weight_scope.eq('prediction_rows')&bounds.group_scope.eq('site_meter')]
    assert not bounds.duplicated(['site_id','meter','feature']).any()
    all_parts=[];counts=[];log=[];all_ids=[]
    for meter in range(4):
        rows=projected_read(PREPARED/f'dev_meter{meter}_rows.parquet','rows',log)
        features=projected_read(PREPARED/f'dev_meter{meter}_features.parquet','features',log)
        assert len(rows)==len(features) and rows.original_row_id.is_unique and rows.meter.eq(meter).all()
        assert np.array_equal(rows.site_id,features.site_id)
        assert rows.timestamp.ge(pd.Timestamp('2016-07-01')).all() and rows.timestamp.lt(pd.Timestamp('2016-09-01')).all()
        output=pd.DataFrame({'original_row_id':rows.original_row_id.to_numpy(copy=True)})
        all_ids.append(output.original_row_id.to_numpy(copy=True))
        for col in FOCUS:
            table=bounds.loc[bounds.meter.eq(meter)&bounds.feature.eq(col)].set_index('site_id')
            ix=table.index.get_indexer(rows.site_id);found=ix>=0
            low=np.full(len(rows),np.nan);high=low.copy();known=np.zeros(len(rows),dtype=bool)
            low[found]=table.train_minimum.to_numpy()[ix[found]]
            high[found]=table.train_maximum.to_numpy()[ix[found]]
            known[found]=table.training_support.to_numpy()[ix[found]]=='available'
            values=features[col].to_numpy(dtype='float64')
            codes=classify(values,low,high,known)
            output[col+'_support_status']=pd.Categorical.from_codes(codes,categories=STATUSES)
            for site,positions in rows.groupby('site_id',sort=True).indices.items():
                observed=np.bincount(codes[positions],minlength=len(STATUSES))
                assert int(observed.sum())==len(positions)
                reference=table.loc[site]
                expected=[int(reference.dev_missing),int(reference.unassessable_dev_finite),
                          int(reference.minmax_below),int(reference.assessable_dev_finite-reference.minmax_outside),
                          int(reference.minmax_above)]
                np.testing.assert_array_equal(observed,expected)
                for status,n in zip(STATUSES,observed):
                    counts.append(dict(site_id=int(site),meter=meter,feature=col,status=status,n=int(n)))
        all_parts.append(output)
    out=pd.concat(all_parts,ignore_index=True).sort_values('original_row_id',kind='stable').reset_index(drop=True)
    assert len(out)==frozen['expected_rows'] and out.original_row_id.is_unique
    np.testing.assert_array_equal(out.original_row_id,np.sort(np.concatenate(all_ids)))
    assert list(out)==frozen['output_columns']
    path=dest/'dev_weather_support_masks.parquet';out.to_parquet(path,index=False)
    # Only this newly generated ID/status artifact is decoded in the roundtrip.
    restored=pd.read_parquet(path,columns=frozen['output_columns'])
    pd.testing.assert_frame_equal(out,restored,check_exact=True)
    detail=pd.DataFrame(counts);detail.to_csv(dest/'counts_by_site_meter.csv',index=False)
    overall=detail.groupby(['feature','status'],sort=False,as_index=False).n.sum()
    assert overall.groupby('feature').n.sum().eq(frozen['expected_rows']).all()
    overall.to_csv(dest/'counts_overall.csv',index=False)
    dump(dest/'projection_read_log.json',log)
    verify(frozen)
    receipt=dict(status='PASS_COVARIATE_ONLY_ROW_MASKS',rows=len(out),all_original_ids_retained_once=True,
        original_id_order='ascending',five_status_partition=True,missing_vs_unassessable_separate=True,
        site_meter_bounds_only=True,no_global_bounds_used=True,all_threshold_directions_checked=True,
        all_site_meter_counts_match_frozen_diagnostic=True,serialization_roundtrip_exact=True,
        source_hashes_unchanged=True,energy_columns_decoded=[],gte_columns_decoded=[],
        prediction_files_read=[],model_fits=0,density_model_fits=0,candidate_admission=False,
        mask_routing_performed=False,thread_ceiling=2,gpu=False)
    dump(dest/'checks.json',receipt)
    dump(dest/'manifest.json',dict(status='completed',created_utc=datetime.now(timezone.utc).isoformat(),
        mask_freeze_sha256=sha(HERE/'mask_freeze_v1.json'),
        artifacts_sha256={p.name:sha(p) for p in dest.iterdir() if p.is_file()},checks=receipt))
    print(json.dumps(receipt),flush=True);print(overall.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--run',action='store_true')
    args=p.parse_args();assert args.freeze != args.run
    freeze() if args.freeze else run()
