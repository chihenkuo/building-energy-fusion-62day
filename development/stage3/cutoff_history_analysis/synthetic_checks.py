"""Independent small arithmetic/scoring tests with no production data access."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import hashlib,importlib.util,json,math,sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'score_cutoff_history.py'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def oracle(y,p,b,m):
    values=[(float(t)-max(float(q),0))**2 for t,q in zip(y,p)]
    groups={}
    for value,bi,mi in zip(values,b,m):groups.setdefault((int(bi),int(mi)),[]).append(value)
    pooled=math.sqrt(sum(values)/len(values))
    macro=sum(math.sqrt(sum(v)/len(v)) for v in groups.values())/len(groups)
    return pooled,macro,sum(values)

def main():
    target=HERE/'synthetic_checks.json';assert not target.exists(),'Keep previous test evidence'
    before=sha(SOURCE)
    spec=importlib.util.spec_from_file_location('independent_scorer_synthetic',SOURCE)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    # Prohibit all Parquet access. No actual candidate manifest/results may be read either.
    real_parquet=pd.read_parquet;real_schema=scorer.pq.read_schema
    def deny(*args,**kwargs):raise AssertionError('Synthetic tests attempted production data I/O')
    pd.read_parquet=deny;scorer.pq.read_schema=deny
    y=np.array([0,2,1,0,3,1],dtype='float64')
    b=np.array([0,0,0,1,1,2]);m=np.array([0,0,1,0,0,3])
    p=np.array([[-1,0,.2],[1,0,1],[3,1,2],[0,1,2],[4,2,0],[1,2,1]],dtype='float64')
    errors,keys=scorer.pair_components(y,p,b,m)
    full=scorer.score_mask(errors,keys,np.ones(len(y),dtype=bool))
    assert math.isclose(full[0]['pooled_rmsle'],1.,abs_tol=1e-15)
    assert math.isclose(full[0]['macro_building_meter_rmsle'],(2+math.sqrt(2))/4,abs_tol=1e-15)
    for mask in [np.ones(len(y),dtype=bool),m==0,y==0,y>0,np.array([1,0,1,0,0,1],dtype=bool)]:
        calculated=scorer.score_mask(errors,keys,mask)
        for j,r in enumerate(calculated):
            micro,macro,sse=oracle(y[mask],p[mask,j],b[mask],m[mask])
            assert math.isclose(r['pooled_rmsle'],micro,rel_tol=1e-14,abs_tol=1e-14)
            assert math.isclose(r['macro_building_meter_rmsle'],macro,rel_tol=1e-14,abs_tol=1e-14)
            assert math.isclose(r['squared_log_error_sum'],sse,rel_tol=1e-14,abs_tol=1e-14)
    assert scorer.score_mask(errors,keys,np.zeros(len(y),dtype=bool))==[]
    clusters,weights,pooled,macro=scorer.cluster_bootstrap(errors,keys,37,20261009)
    again=scorer.cluster_bootstrap(errors,keys,37,20261009)
    for a,c in zip((clusters,weights,pooled,macro),again):np.testing.assert_array_equal(a,c)
    assert np.all(weights.sum(axis=1)==len(clusters))
    for rep in range(len(weights)):
        # Explicitly expand sampled buildings; independent of scorer's aggregate formula.
        index=[]
        for cluster,count in zip(clusters,weights[rep]):
            for _ in range(int(count)):index.extend(np.flatnonzero(b==cluster).tolist())
        # Macro requires repeated copies of every pair when a building is drawn repeatedly.
        pair_sums=[]
        for j in range(p.shape[1]):
            scalar_sse=sum((float(y[i])-max(float(p[i,j]),0))**2 for i in index)
            expected_pool=math.sqrt(scalar_sse/len(index))
            pair_values=[]
            for cluster,count in zip(clusters,weights[rep]):
                for meter in sorted(set(m[b==cluster])):
                    mask=(b==cluster)&(m==meter)
                    pr=oracle(y[mask],p[mask,j],b[mask],m[mask])[0]
                    pair_values.extend([pr]*int(count))
            expected_macro=sum(pair_values)/len(pair_values)
            assert math.isclose(pooled[rep,j],expected_pool,rel_tol=1e-14,abs_tol=1e-14)
            assert math.isclose(macro[rep,j],expected_macro,rel_tol=1e-14,abs_tol=1e-14)
    identical=np.column_stack([errors[:,0],errors[:,0]])
    _,_,ip,im=scorer.cluster_bootstrap(identical,keys,37,20261009)
    ci=scorer.bootstrap_comparisons(['a','b'],[['a','b']],ip,im)[0]
    assert all(v==0 for k,v in ci.items() if k.endswith(('p025','p50','p975')))
    assert 0<ci['pooled_rmsle_improvement_pct_defined_replicates']<=37
    for j,r in enumerate(full):r['model']=f'm{j}'
    diff=scorer.comparisons(full,['m0','m1','m2'],[['m0','m1']])[0]
    expected=100*(full[1]['pooled_rmsle']-full[0]['pooled_rmsle'])/full[1]['pooled_rmsle']
    assert math.isclose(diff['pooled_rmsle_improvement_pct'],expected,rel_tol=1e-14)
    # Every fixed stratum partition covers exactly the original rows, including unknowns.
    hrs=np.array([0,167,168,719,720,1487])
    meta=pd.DataFrame({'original_row_id':np.arange(6),'building_id':b,'meter':m,'site_id':0,
        'timestamp':pd.Timestamp('2016-07-01')+pd.to_timedelta(hrs,unit='h')})
    hist=pd.DataFrame({'history_missing':[0,0,0,0,0,1],'history_age_hours':[1,2,24,168,169,np.nan],
        'history_latest_zero':[1,0,1,0,0,np.nan]})
    strata=scorer.masks(meta,y,hist)
    hor={label:np.flatnonzero(mask).tolist() for group,label,mask in strata if group=='horizon'}
    assert hor=={'days_01_07':[0,1],'days_08_30':[2,3],'days_31_62':[4,5]}
    ages={label:np.flatnonzero(mask).tolist() for group,label,mask in strata if group=='history_age'}
    assert ages=={'missing_history':[5],'previous_hour':[0],'gap_over1_to24h':[1,2],'stale_over24_to168h':[3],'stale_over168h':[4]}
    scorer.equal_metadata(meta,meta.copy())
    broken=meta.iloc[::-1]
    try:scorer.equal_metadata(meta,broken)
    except AssertionError:pass
    else:raise AssertionError('Reordered IDs not rejected')
    # An incomplete candidate must fail before schemas, hashes, metadata cache or predictions.
    config=json.loads((HERE/'analysis_config.json').read_text(encoding='utf-8'))
    original_read=scorer.read;original_sha=scorer.sha
    def mock_read(path):
        name=Path(path).parent.name
        if name==config['snapshot_tag']:return {'status':'completed_actual_feature_preflight','jul_aug_targets_read':False}
        if name in config['candidate_tags'].values():return {'status':'running' if name=='cutoff_level_v1' else 'completed'}
        if name=='full_data_v1':return {'status':'completed'}
        raise AssertionError('Completion guard read unexpected path')
    scorer.read=mock_read;scorer.sha=deny
    try:scorer.validate_completion_and_inputs(config)
    except AssertionError as error:assert 'All three arms' in str(error)
    else:raise AssertionError('Incomplete candidate was not rejected')
    scorer.read=original_read;scorer.sha=original_sha
    pd.read_parquet=real_parquet;scorer.pq.read_schema=real_schema
    assert sha(SOURCE)==before
    result=dict(status='passed_synthetic_only',production_data_files_read=[],base_models_fitted=0,
        scorer_sha256=before,test_sha256=sha(Path(__file__)),
        checks=dict(independent_scalar_clipped_rmsle=True,independent_mean_pair_rmsle_unequal_pairs_and_hours=True,
            zero_positive_subset_and_empty_scope=True,building_bootstrap_explicit_resampling_oracle=True,
            same_cluster_draws_for_every_model_and_metric=True,seed_replay_exact=True,
            identical_predictions_have_exact_zero_paired_intervals=True,relative_improvement_sign_and_scale=True,
            horizon_endpoints_and_complete_partitions=True,missing_stale_age_boundaries_and_unknown_preserved=True,
            reordered_raw_metadata_ids_rejected=True,incomplete_candidate_rejected_before_any_prediction_schema_or_data=True))
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':result['status'],'scorer_sha256':before,'checks':len(result['checks'])}))

if __name__=='__main__':main()
