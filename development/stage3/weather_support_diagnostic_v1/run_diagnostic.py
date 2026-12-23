"""Bounded projected-column diagnostic on frozen prepared features. No models."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
import gc
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)

HERE=Path(__file__).resolve().parent
CONFIG=HERE/'config.json'
META=['original_row_id','building_id','meter','site_id','timestamp']
WEATHER=['air_temperature','cloud_coverage','dew_temperature','precip_depth_1_hr',
         'sea_level_pressure','wind_direction','wind_speed','air_temperature_mean_lag7',
         'air_temperature_std_lag7','air_temperature_mean_lag73','air_temperature_std_lag73']
SUPPORT=['air_temperature','dew_temperature','air_temperature_mean_lag7','air_temperature_mean_lag73']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def log(text):print(datetime.now().strftime('%H:%M:%S')+' '+text,flush=True)


def stats(a):
    a=np.asarray(a,dtype='float64')
    assert not np.isinf(a).any()
    finite=a[np.isfinite(a)]
    n=len(a);count=len(finite)
    bounds=(float(np.min(finite)),float(np.max(finite)),
            float(np.quantile(finite,.01,method='linear')),
            float(np.quantile(finite,.99,method='linear'))) if count else (np.nan,)*4
    return dict(n=n,n_finite=count,n_missing=n-count,
                missing_fraction=(n-count)/n if n else np.nan,
                minimum=bounds[0],maximum=bounds[1],q01=bounds[2],q99=bounds[3])


def support(a,b):
    a=np.asarray(a,dtype='float64');b=np.asarray(b,dtype='float64')
    ts=stats(a);ds=stats(b);good=np.isfinite(b)
    status='no_training_rows' if ts['n']==0 else ('no_finite_training_values' if ts['n_finite']==0 else 'available')
    assessable=ds['n_finite'] if status=='available' else 0
    result=dict(train_rows=ts['n'],dev_rows=ds['n'],train_finite=ts['n_finite'],
                dev_finite=ds['n_finite'],dev_missing=ds['n_missing'],
                training_support=status,assessable_dev_finite=assessable,
                unassessable_dev_finite=ds['n_finite']-assessable,
                train_minimum=ts['minimum'],train_maximum=ts['maximum'],train_q01=ts['q01'],train_q99=ts['q99'])
    for tag,lo,hi in [('minmax','minimum','maximum'),('q01q99','q01','q99')]:
        below=int((b[good]<ts[lo]).sum()) if status=='available' else 0
        above=int((b[good]>ts[hi]).sum()) if status=='available' else 0
        outside=below+above
        result.update({tag+'_below':below,tag+'_above':above,tag+'_outside':outside,
                       tag+'_outside_fraction_assessable':outside/assessable if assessable else np.nan,
                       tag+'_outside_fraction_all_dev':outside/ds['n'] if ds['n'] and status=='available' else np.nan})
    assert assessable+result['unassessable_dev_finite']+result['dev_missing']==ds['n']
    return result


def unique_weather(frame):
    """One site/timestamp value; verify all duplicate values, including NaNs."""
    columns=['site_id','timestamp']+WEATHER
    u=frame[columns].drop_duplicates(['site_id','timestamp']).reset_index(drop=True)
    index=pd.MultiIndex.from_frame(u[['site_id','timestamp']])
    positions=index.get_indexer(pd.MultiIndex.from_frame(frame[['site_id','timestamp']]))
    assert (positions>=0).all()
    for c in WEATHER:
        actual=frame[c].to_numpy();expected=u[c].to_numpy()[positions]
        assert np.all((actual==expected)|(np.isnan(actual)&np.isnan(expected))),c
    return u


def projected_read(path,columns,kind,read_log):
    allowed=META if kind=='rows' else ['site_id']+WEATHER
    if list(columns)!=allowed or Path(path).name not in {
            f'{part}_meter{m}_{kind}.parquet' for part in ('train','dev') for m in range(4)}:
        raise ValueError('Forbidden input or column projection')
    # This is the sole data-decoding entry point in this program.
    table=pq.read_table(path,columns=columns,use_threads=False)
    assert table.column_names==allowed
    read_log.append(dict(path=str(path),columns=columns,rows=table.num_rows))
    return table.to_pandas(use_threads=False)


def synthetic():
    # Independent hand calculations, including exact strict-boundary semantics.
    s=stats([0,0,0,10,np.nan])
    assert s['n']==5 and s['n_missing']==1 and s['missing_fraction']==.2
    assert s['minimum']==0 and s['maximum']==10 and s['q01']==0
    assert abs(s['q99']-9.7)<1e-12
    x=support([0,10],[0,10,-1,11,5,np.nan])
    assert x['minmax_outside']==2 and x['q01q99_outside']==4 and x['dev_missing']==1
    assert x['minmax_outside_fraction_assessable']==2/5 and x['minmax_outside_fraction_all_dev']==2/6
    assert support([], [1,np.nan])['training_support']=='no_training_rows'
    assert support([np.nan], [1])['training_support']=='no_finite_training_values'
    assert support([np.nan], [1])['unassessable_dev_finite']==1
    assert np.isnan(support([np.nan], [1])['minmax_outside_fraction_assessable'])
    f=pd.DataFrame({'site_id':[0,0,0], 'timestamp':pd.to_datetime(['2016-01-01','2016-01-01','2016-01-02'])})
    for c in WEATHER:f[c]=[0.,0.,10.]
    u=unique_weather(f)
    assert len(u)==2 and stats(f.air_temperature)['q01']!=stats(u.air_temperature)['q01']
    f.loc[1,'air_temperature']=1
    try:unique_weather(f)
    except AssertionError:pass
    else:raise AssertionError('Conflicting repeated weather must fail')
    for name,columns in [('train_meter0_rows.parquet',META+['native_target_log']),
                         ('dev_meter0_features.parquet',['site_id']+WEATHER+['gte_meter_building_id_hour']),
                         ('dev_predictions.parquet',['site_id']+WEATHER)]:
        try:projected_read(Path('nonexistent')/name,columns,'rows' if '_rows' in name else 'features',[])
        except ValueError:pass
        else:raise AssertionError('Projection guard failed')
    return dict(status='PASS_SYNTHETIC_ONLY',checks={
        'manual_counts_quantiles_denominators':True,'strict_outside_edges_and_missingness':True,
        'absent_vs_all_missing_training_distinct':True,'duplicate_value_consistency':True,
        'row_vs_unique_quantile_difference':True,'forbidden_projection_rejected_before_open':True},
        real_data_reads=False,model_fits=0)


def freeze():
    dest=HERE/'freeze.json'
    assert not dest.exists(),'Preserve existing freeze'
    cfg=read_json(CONFIG)
    assert cfg['metadata_columns']==META and cfg['feature_columns']==['site_id']+WEATHER
    assert cfg['support_features']==SUPPORT
    receipt=synthetic();dump(HERE/'synthetic_checks.json',receipt)
    prepared=HERE.parent/cfg['prepared_directory']
    pm=read_json(prepared/'manifest.json')
    assert pm['status']=='completed_actual_feature_preparation'
    files={}
    for part in ('train','dev'):
        for m in range(4):
            for kind in ('features','rows'):
                name=f'{part}_meter{m}_{kind}.parquet'
                files[name]=pm['artifacts_sha256'][name]
    sources={str(p.resolve()):sha(p) for p in [Path(__file__),CONFIG,HERE/'synthetic_checks.json',prepared/'manifest.json']}
    dump(dest,dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sources,
                   prepared_files_expected_sha256=files,
                   scope='No numerical data decoded before this freeze; prepared expected hashes copied from frozen manifest'))
    log('Synthetic PASS; script/config/input identities frozen before feature decoding')


def verify_sources(frozen,prepared,all_inputs=True):
    for path,digest in frozen['source_sha256'].items():assert sha(path)==digest,path
    if all_inputs:
        for name,digest in frozen['prepared_files_expected_sha256'].items():
            assert sha(prepared/name)==digest,name


def run():
    cfg=read_json(CONFIG);prepared=HERE.parent/cfg['prepared_directory']
    frozen=read_json(HERE/'freeze.json');dest=HERE/'run_v1'
    assert not dest.exists(),'Preserve prior run'
    verify_sources(frozen,prepared)
    dest.mkdir()
    distributions=[];supports=[];coverage=[];read_log=[]
    global_arrays={part:{c:[] for c in WEATHER} for part in ('train','dev')}
    unique_frames={part:[] for part in ('train','dev')}
    ids={part:[] for part in ('train','dev')}

    def append_pair(train,dev,weight,scope,site,meter):
        info=dict(weight_scope=weight,group_scope=scope,site_id=site,meter=meter)
        for c in WEATHER:
            for part,frame in [('train',train),('dev',dev)]:
                distributions.append({**info,'feature':c,'split':part,**stats(frame[c].to_numpy())})
            if c in SUPPORT:supports.append({**info,'feature':c,**support(train[c].to_numpy(),dev[c].to_numpy())})

    for m in range(4):
        parts={};unique={}
        for part in ('train','dev'):
            log(f'Decode allowed projections only: {part}, meter {m}')
            rp=prepared/f'{part}_meter{m}_rows.parquet';fp=prepared/f'{part}_meter{m}_features.parquet'
            rows=projected_read(rp,META,'rows',read_log)
            features=projected_read(fp,['site_id']+WEATHER,'features',read_log)
            assert len(rows)==len(features) and rows.original_row_id.is_unique and rows.meter.eq(m).all()
            assert np.array_equal(rows.site_id,features.site_id)
            assert rows.original_row_id.is_monotonic_increasing
            lo,hi=('2016-01-01','2016-07-01') if part=='train' else ('2016-07-01','2016-09-01')
            assert rows.timestamp.ge(pd.Timestamp(lo)).all() and rows.timestamp.lt(pd.Timestamp(hi)).all()
            ids[part].append(rows.original_row_id.to_numpy(copy=True))
            for c in WEATHER:
                a=features[c].to_numpy(copy=True);assert not np.isinf(a).any()
                rows[c]=a;global_arrays[part][c].append(a)
            unique[part]=unique_weather(rows)
            unique_frames[part].append(unique[part])
            parts[part]=rows
            for site,g in rows.groupby('site_id',sort=True):
                coverage.append(dict(split=part,site_id=int(site),meter=m,n_rows=len(g),
                    n_buildings=int(g.building_id.nunique()),n_unique_site_time=int(g.timestamp.nunique()),
                    first_timestamp=str(g.timestamp.min()),last_timestamp=str(g.timestamp.max())))
            del features
        sites=sorted(set(parts['train'].site_id)|set(parts['dev'].site_id))
        for site in sites:
            tr=parts['train'].loc[parts['train'].site_id.eq(site)]
            de=parts['dev'].loc[parts['dev'].site_id.eq(site)]
            append_pair(tr,de,'prediction_rows','site_meter',int(site),m)
            tr=unique['train'].loc[unique['train'].site_id.eq(site)]
            de=unique['dev'].loc[unique['dev'].site_id.eq(site)]
            append_pair(tr,de,'unique_site_time_within_meter','site_meter',int(site),m)
        del parts,unique,rows,tr,de
        gc.collect()

    for part in ('train','dev'):
        all_ids=np.concatenate(ids[part]);assert len(np.unique(all_ids))==len(all_ids)
        assert len(all_ids)==cfg['expected_'+part+'_rows']
        ids[part]=all_ids
    assert np.intersect1d(ids['train'],ids['dev']).size==0
    counts={part:len(ids[part]) for part in ids};del ids
    # Pooled prediction-row reference. Different climate sites can hide one
    # another's extreme values; conditional aggregates below remain separate.
    for c in WEATHER:
        a=np.concatenate(global_arrays['train'][c]);b=np.concatenate(global_arrays['dev'][c])
        info=dict(weight_scope='prediction_rows',group_scope='overall_global_bounds',site_id=-1,meter=-1,feature=c)
        for part,value in [('train',a),('dev',b)]:distributions.append({**info,'split':part,**stats(value)})
        if c in SUPPORT:supports.append({**info,**support(a,b)})
        global_arrays['train'][c]=[];global_arrays['dev'][c]=[]
        del a,b
    del global_arrays
    # Now collapse repetitions both across buildings AND across meter types.
    overall_unique={part:unique_weather(pd.concat(unique_frames[part],ignore_index=True)) for part in ('train','dev')}
    append_pair(overall_unique['train'],overall_unique['dev'],'unique_site_time_across_meters','overall_global_bounds',-1,-1)
    sites=sorted(set(overall_unique['train'].site_id)|set(overall_unique['dev'].site_id))
    for site in sites:
        append_pair(overall_unique['train'].loc[overall_unique['train'].site_id.eq(site)],
                    overall_unique['dev'].loc[overall_unique['dev'].site_id.eq(site)],
                    'unique_site_time_across_meters','site',int(site),-1)

    dist=pd.DataFrame(distributions);sup=pd.DataFrame(supports);aggregates=[]
    for weight,scope in [('prediction_rows','site_meter'),('unique_site_time_within_meter','site_meter'),
                         ('unique_site_time_across_meters','site')]:
        selected=sup.loc[sup.weight_scope.eq(weight)&sup.group_scope.eq(scope)]
        for c,g in selected.groupby('feature',sort=False):
            r=dict(weight_scope=weight,reference_bounds='each_'+scope,feature=c,
                groups=len(g),groups_without_train_rows=int(g.training_support.eq('no_training_rows').sum()),
                groups_without_finite_train=int(g.training_support.eq('no_finite_training_values').sum()))
            for name in ['train_rows','dev_rows','train_finite','dev_finite','dev_missing',
                         'assessable_dev_finite','unassessable_dev_finite']:
                r[name]=int(g[name].sum())
            for tag in ['minmax','q01q99']:
                for kind in ['below','above','outside']:r[tag+'_'+kind]=int(g[tag+'_'+kind].sum())
                r[tag+'_outside_fraction_assessable']=r[tag+'_outside']/r['assessable_dev_finite'] if r['assessable_dev_finite'] else np.nan
                r[tag+'_outside_fraction_all_dev']=r[tag+'_outside']/r['dev_rows'] if r['dev_rows'] else np.nan
            assert r['dev_missing']+r['assessable_dev_finite']+r['unassessable_dev_finite']==r['dev_rows']
            aggregates.append(r)
    agg=pd.DataFrame(aggregates)
    # Separate unassessable groups are not counted as in-support in conditional rates.
    assert all(g.dev_rows.eq(cfg['expected_dev_rows']).all() for _,g in
               agg.loc[agg.weight_scope.eq('prediction_rows')].groupby('feature'))
    dist.to_csv(dest/'distributions.csv',index=False)
    sup.to_csv(dest/'support_by_group.csv',index=False)
    agg.to_csv(dest/'conditional_support_overall.csv',index=False)
    pd.DataFrame(coverage).to_csv(dest/'row_coverage.csv',index=False)
    dump(dest/'projection_read_log.json',read_log)
    verify_sources(frozen,prepared)
    checks=dict(status='PASS_COVARIATE_ONLY_DIAGNOSTIC',train_rows=counts['train'],dev_rows=counts['dev'],
        unique_train_site_time=len(overall_unique['train']),unique_dev_site_time=len(overall_unique['dev']),
        source_file_hashes_unchanged=True,exact_prepared_hashes_match=True,all_row_ids_unique_and_disjoint=True,
        metadata_feature_rows_and_site_alignment=True,all_duplicate_weather_values_consistent=True,
        strict_column_projections=True,energy_columns_decoded=[],gte_columns_decoded=[],
        prediction_files_opened=[],source_tables_opened=len(read_log),model_fits=0,density_model_fits=0,
        generated_weights=False,candidate_admission=False,thread_ceiling=2,gpu=False,
        missing_and_unassessable_denominators_preserved=True)
    dump(dest/'checks.json',checks)
    hashes={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    dump(dest/'manifest.json',dict(status='completed',created_utc=datetime.now(timezone.utc).isoformat(),
        source_freeze_sha256=sha(HERE/'freeze.json'),artifacts_sha256=hashes,checks=checks,
        input_hashing='Opaque SHA256 bytes for provenance; only logged projected columns were decoded'))
    log(json.dumps(checks))
    print(agg.to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    assert args.freeze != args.run,'Choose exactly --freeze or --run'
    freeze() if args.freeze else run()
