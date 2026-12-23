"""Post-fit metadata-defined legacy-cleaning strata. Does not alter predictions."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
BASE=HERE/'baseline_v1';DEST=HERE/'baseline_legacy_strata_v1'
FAMILY='meter_lgb_forward_baseline'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def summarize(frame,mask,cold,total_sse):
    y=frame.target_log.to_numpy(dtype='float64');p=frame[FAMILY].to_numpy(dtype='float64')
    e=np.square(y-p);n=int(mask.sum())
    result={'n':n,'row_share':n/len(frame),'sse':float(e[mask].sum()),
        'sse_share':float(e[mask].sum()/total_sse),'rmsle':float(np.sqrt(e[mask].mean())) if n else None,
        'cold_start_rows':int((mask&cold).sum()),'known_pair_rows':int((mask&~cold).sum()),'by_meter':{}}
    for name,m in [('cold_start',mask&cold),('known_pair',mask&~cold)]:
        result[name+'_rmsle']=float(np.sqrt(e[m].mean())) if m.any() else None
    for meter in range(4):
        m=mask&(frame.meter.to_numpy()==meter)
        result['by_meter'][str(meter)]={'n':int(m.sum()),'sse':float(e[m].sum()),'rmsle':float(np.sqrt(e[m].mean())) if m.any() else None}
    return result

def main():
    if DEST.exists():raise RuntimeError('Refusing to overwrite descriptive snapshot')
    manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='completed'
    meta=pd.read_parquet(RESEARCH/'data_cache/train_month01_06.parquet',columns=['original_row_id','building_id','meter']).set_index('original_row_id')
    protocol=json.loads((HERE/'origins_v1/protocol.json').read_text(encoding='utf-8'))
    result={'status':'descriptive_metadata_defined_strata_no_prediction_changes',
        'primary_estimand':'All raw observed benchmark meter readings in each score month, assessed in native-unit log1p space.',
        'physical_energy_boundary':'The recorded benchmark outcome is not an independently verified latent physical-energy measurement. Legacy exclusions identify rule-defined training groups, not proof that every observation in those groups is faulty or that a model predicts physical truth.',
        'group_definitions':{'building_1099':'building_id == 1099',
            'early_meter0_building_le104':'building_id <= 104 AND meter == 0 AND timestamp < 2016-05-20',
            'remainder':'Complement of the two disjoint metadata-defined groups'},
        'limitations':['No target value determines membership in the three legacy groups.',
            'All-row RMSLE remains primary. No row is deleted and no hard-coded prediction repair is applied.',
            'Later score-month readings for buildings <=104 can remain cold-start because earlier fit history was removed, even though their score rows now fall in the remainder stratum.',
            'Stratum summaries interpret this retrospective development benchmark and are not a replacement headline for model selection or literature comparison.'],
        'origins':{},'source_sha256':{str(Path(__file__).relative_to(RESEARCH)):sha(Path(__file__))}}
    for origin in protocol['origin_definitions']:
        name=origin['name'];folder=BASE/name
        local=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        assert local['status']=='completed'
        predpath=folder/'score_predictions.parquet'
        assert sha(predpath)==local['artifacts_sha256']['score_predictions.parquet']
        frame=pd.read_parquet(predpath)
        expected=np.load(HERE/'origins_v1'/name/'score_row_ids.npy',allow_pickle=False)
        assert np.array_equal(frame.original_row_id.to_numpy(),expected)
        train_ids=np.load(HERE/'origins_v1'/name/'train_row_ids.npy',allow_pickle=False)
        trainmeta=meta.loc[train_ids]
        fit_keys=trainmeta.building_id.to_numpy(dtype='int64')*4+trainmeta.meter.to_numpy()
        keys=frame.building_id.to_numpy(dtype='int64')*4+frame.meter.to_numpy()
        cold=~np.isin(keys,fit_keys)
        a=frame.building_id.eq(1099).to_numpy()
        b=(frame.building_id.le(104)&frame.meter.eq(0)&frame.timestamp.lt(pd.Timestamp('2016-05-20'))).to_numpy()
        assert not (a&b).any()
        c=~(a|b)
        e=np.square(frame.target_log.to_numpy(dtype='float64')-frame[FAMILY].to_numpy(dtype='float64'))
        total=float(e.sum())
        strata={key:summarize(frame,mask,cold,total) for key,mask in [('building_1099',a),('early_meter0_building_le104',b),('remainder',c)]}
        assert sum(s['n'] for s in strata.values())==len(frame)
        assert np.isclose(sum(s['sse'] for s in strata.values()),total,rtol=1e-12,atol=1e-6)
        primary=json.loads((folder/'results.json').read_text(encoding='utf-8'))[0]
        assert abs(float(np.sqrt(e.mean()))-primary['rmsle'])<1e-12
        result['origins'][name]={'all_rows':{'n':len(frame),'rmsle':primary['rmsle'],'sse':total},'legacy_strata':strata}
        result['source_sha256'][str(predpath.relative_to(RESEARCH))]=sha(predpath)
        result['source_sha256'][str((folder/'manifest.json').relative_to(RESEARCH))]=sha(folder/'manifest.json')
    DEST.mkdir(parents=True)
    (DEST/'legacy_strata.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Rolling baseline: legacy-cleaning groups','',result['primary_estimand'],'',result['physical_energy_boundary'],'',
        '| Score origin | Metadata-defined group | Rows | RMSLE | Share of all squared log error | Cold-start rows |',
        '|---|---|---:|---:|---:|---:|']
    for name,r in result['origins'].items():
        lines.append(f"| {name} | ALL ROWS (primary) | {r['all_rows']['n']:,} | {r['all_rows']['rmsle']:.6f} | 100% | — |")
        for group,s in r['legacy_strata'].items():
            score='not applicable' if s['rmsle'] is None else f"{s['rmsle']:.6f}"
            lines.append(f"| {name} | {group} | {s['n']:,} | {score} | {100*s['sse_share']:.3f}% | {s['cold_start_rows']:,} |")
    lines.extend(['']+['- '+x for x in result['limitations']])
    (DEST/'legacy_strata.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result['origins'],indent=2))
if __name__=='__main__':main()
