"""Synthetic-only independent numerical and information-boundary review."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import hashlib,importlib.util,json,math,sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'cutoff_history_experiment/history_features.py'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def scalar(history,building,meter,cutoff):
    # Independent implementation deliberately uses Python lists and scalar arithmetic.
    rows=sorted([(pd.Timestamp(r.timestamp),float(r.meter_reading)) for r in history.itertuples()
        if r.building_id==building and r.meter==meter and pd.Timestamp(r.timestamp)<cutoff])
    result={}
    for days in [7,30,90]:
        values=[y for t,y in rows if t>=cutoff-pd.Timedelta(days=days)]
        logs=[math.log1p(y) for y in values]
        result[f'history_log1p_count_{days}d']=math.log1p(len(values))
        result[f'history_mean_log_{days}d']=sum(logs)/len(logs) if logs else np.nan
        result[f'history_zero_fraction_{days}d']=sum(y==0 for y in values)/len(values) if values else np.nan
        if days in [30,90]:
            mean=sum(logs)/len(logs) if logs else np.nan
            result[f'history_std_log_{days}d']=math.sqrt(sum((x-mean)**2 for x in logs)/len(logs)) if logs else np.nan
    result['history_missing']=float(not rows)
    result['history_last_log']=math.log1p(rows[-1][1]) if rows else np.nan
    result['history_latest_zero']=float(rows[-1][1]==0) if rows else np.nan
    result['history_age_hours']=(cutoff-rows[-1][0]).total_seconds()/3600 if rows else np.nan
    if rows:
        length=1
        for j in range(len(rows)-2,-1,-1):
            if rows[j+1][0]-rows[j][0]!=pd.Timedelta(hours=1) or (rows[j+1][1]==0)!=(rows[j][1]==0):break
            length+=1
        previous=len(rows)-length-1
        censored=previous<0 or rows[previous+1][0]-rows[previous][0]!=pd.Timedelta(hours=1)
        result['history_log1p_spell_hours']=math.log1p(length)
        result['history_spell_left_censored']=float(censored)
    else:
        result['history_log1p_spell_hours']=np.nan;result['history_spell_left_censored']=np.nan
    return result

def reject(function,*args):
    try:function(*args)
    except ValueError:return True
    raise AssertionError('Expected ValueError was not raised')

def main():
    target=HERE/'feature_oracle_result.json'
    assert not target.exists(),'Preserve existing audit'
    before=sha(SOURCE)
    spec=importlib.util.spec_from_file_location('independently_reviewed_history_features',SOURCE)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    rows=[]
    def add(b,m,dates,values):
        for date,value in zip(dates,values):rows.append(dict(original_row_id=len(rows)+100,building_id=b,meter=m,site_id=0,timestamp=pd.Timestamp(date),meter_reading=float(value)))
    add(10,0,['2016-01-01','2016-01-02','2016-03-01','2016-03-02','2016-03-24 23:00','2016-03-25','2016-03-31 20:00','2016-03-31 21:00','2016-03-31 23:00','2016-04-01','2016-04-02'],[8,0,15,3,2,0,7,0,0,55,99])
    add(10,1,['2016-03-31 21:00','2016-03-31 22:00','2016-03-31 23:00'],[5,0,0])
    add(11,2,['2016-01-01'],[0])
    add(13,0,['2016-04-01','2016-04-02'],[1,2])
    history=pd.DataFrame(rows).sample(frac=1,random_state=13).reset_index(drop=True)
    roster=pd.DataFrame({'building_id':[10,10,11,12,13],'meter':[0,1,2,3,0]})
    cutoff=pd.Timestamp('2016-04-01')
    snapshots=helper.build_snapshots(history,roster,{3:cutoff})
    assert len(helper.CUTOFF_COLUMNS)==2 and len(helper.LEVEL_COLUMNS)==11 and len(helper.STATE_COLUMNS)==6
    assert len(snapshots)==len(roster)
    for row in snapshots.itertuples(index=False):
        expected=scalar(history,row.building_id,row.meter,cutoff)
        for key,value in expected.items():
            actual=getattr(row,key)
            assert (np.isnan(actual) if np.isnan(value) else math.isclose(actual,value,rel_tol=1e-13,abs_tol=1e-13)),(row.building_id,row.meter,key,actual,value)
    poison=history.copy();poison.loc[poison.timestamp.ge(cutoff),'meter_reading']=np.nan
    pd.testing.assert_frame_equal(snapshots,helper.build_snapshots(poison,roster,{3:cutoff}))
    past=history.copy();changed=past.timestamp.eq(pd.Timestamp('2016-03-25'))&past.building_id.eq(10)&past.meter.eq(0)
    past.loc[changed,'meter_reading']=100
    altered=helper.build_snapshots(past,roster,{3:cutoff})
    a=snapshots.loc[snapshots.building_id.eq(10)&snapshots.meter.eq(0),'history_mean_log_7d'].iloc[0]
    b=altered.loc[altered.building_id.eq(10)&altered.meter.eq(0),'history_mean_log_7d'].iloc[0]
    assert a!=b
    multiple=helper.build_snapshots(history,roster,{3:cutoff,4:pd.Timestamp('2016-04-08')})
    finite=history.copy();finite.loc[finite.timestamp.ge(cutoff),'meter_reading']=12345
    changed_multi=helper.build_snapshots(finite,roster,{3:cutoff,4:pd.Timestamp('2016-04-08')})
    pd.testing.assert_frame_equal(multiple.loc[multiple.origin_index.eq(3)],changed_multi.loc[changed_multi.origin_index.eq(3)])
    assert not multiple.loc[multiple.origin_index.eq(4)].equals(changed_multi.loc[changed_multi.origin_index.eq(4)])
    # Reversed/duplicated DataFrame index and reordered snapshots must not change positional correspondence.
    meta=pd.DataFrame({'original_row_id':[500,501,502,503,504,505],
        'building_id':[13,10,12,11,10,10],'meter':[0,1,3,2,0,0],'site_id':0,
        'timestamp':pd.to_datetime(['2016-04-01','2016-04-01 01:00','2016-04-02','2016-04-03','2016-04-04','2016-04-08'],format='mixed'),
        'meter_reading':[np.nan,-1,np.inf,999999,0,42], 'target_log':[9,8,7,6,5,4]},index=[9,2,9,0,21,5])
    origins=np.array([3,3,3,3,3,4],dtype=np.int8)
    lead=np.array([0,1,24,48,72,0],dtype=np.int16)
    attached=helper.attach_snapshots(meta,origins,lead,multiple.sample(frac=1,random_state=5))
    assert attached.index.equals(meta.index) and len(attached)==len(meta)
    for position,row in enumerate(meta.itertuples(index=False)):
        source=multiple.loc[multiple.building_id.eq(row.building_id)&multiple.meter.eq(row.meter)&multiple.origin_index.eq(origins[position])].iloc[0]
        for name in helper.LEVEL_COLUMNS+helper.STATE_COLUMNS:
            np.testing.assert_allclose(attached.iloc[position][name],source[name],rtol=0,atol=0,equal_nan=True)
    idx=np.flatnonzero(meta.meter.eq(0).to_numpy())
    sub=helper.attach_snapshots(meta.iloc[idx],origins[idx],lead[idx],multiple)
    pd.testing.assert_frame_equal(sub,attached.iloc[idx])
    # Selection like a noncontiguous early-stop ID subset must preserve exact rows.
    es=np.array([5,1,3],dtype=int)
    pd.testing.assert_frame_equal(helper.attach_snapshots(meta.iloc[es],origins[es],lead[es],multiple),attached.iloc[es])
    incompatible=lead.copy();incompatible[0]=1
    reject(helper.attach_snapshots,meta,origins,incompatible,multiple)
    invalid=history.copy();invalid.loc[changed,'meter_reading']=-1
    reject(helper.build_snapshots,invalid,roster,{3:cutoff})
    reject(helper.build_snapshots,pd.concat([history,history.iloc[[0]]]),roster,{3:cutoff})
    absent=multiple.loc[~(multiple.building_id.eq(12)&multiple.meter.eq(3))]
    reject(helper.attach_snapshots,meta,origins,lead,absent)
    assert sha(SOURCE)==before,'Author changed source during test'
    result=dict(status='passed',review_scope='synthetic-only; no actual caches, targets, predictions, fits or features',
        source_sha256={str(SOURCE):before,str(Path(__file__)):sha(Path(__file__))},
        synthetic_history_rows=len(history),roster_pairs=len(roster),attached_rows=len(meta),
        checks=dict(independent_scalar_all_17_history_fields=True,seven_thirty_ninety_day_inclusive_left_exclusive_right=True,
            population_std_ddof0=True,current_and_future_nan_target_invariance=True,eligible_past_positive_control=True,
            later_origin_changes_allowed_earlier_origin_fixed=True,empty_vs_stale_history_distinguished=True,
            gap_and_transition_left_censor=True,unknown_cold_pair_explicit=True,
            attach_shuffled_snapshots_and_duplicate_nonmonotonic_index=True,per_meter_and_early_subset_alignment=True,
            arbitrary_input_targets_ignored_by_attachment=True,invalid_horizon_negative_past_duplicate_id_missing_key_rejected=True))
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':'passed','source_sha256':before,'synthetic_history_rows':len(history),'checks':len(result['checks'])}))

if __name__=='__main__':main()
