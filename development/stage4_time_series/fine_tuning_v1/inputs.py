import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *

def training_inputs(panel,meter,phase):
    need(phase in ['selection','validation','refit'],'Unsupported fitting phase')
    m=read(panel/'manifest.json');cat=pd.read_parquet(panel/'catalog.parquet')
    y=np.load(panel/'past_log.npy',mmap_mode='r');mask=np.load(panel/'past_mask.npy',mmap_mode='r')
    exog=np.load(panel/'calendar_weather.npy',mmap_mode='r');sites={s:i for i,s in enumerate(m['sites'])}
    end=y.shape[1]-HORIZON if phase=='selection' else y.shape[1]
    need(end>=CONTEXT+HORIZON and y.shape[1]==m['history_hours'],'Insufficient/wrong prior horizon')
    inputs=[];ids=[];excluded=[]
    for r in cat.loc[cat.meter.eq(meter)&cat.sequence_eligible].itertuples():
        ix=int(r.series_index);observed=mask[ix,:end]
        first=np.flatnonzero(observed)
        if not len(first):excluded.append(ix);continue
        begin=int(first[0])
        if end-begin<CONTEXT+HORIZON:excluded.append(ix);continue
        if phase=='validation':
            begin=end-CONTEXT-HORIZON
            if not observed[begin:end-HORIZON].any() or not observed[-HORIZON:].any():excluded.append(ix);continue
        values=y[ix,begin:end].copy();values[~mask[ix,begin:end]]=np.nan
        weather=exog[sites[r.site_id],begin:end]
        # No future target values exist in this panel. Known covariates for training
        # windows are sliced by the official dataset from these pre-origin values.
        inputs.append({'target':values,'past_covariates':{c:weather[:,j].copy() for j,c in enumerate(EXOG)},'future_covariates':{c:None for c in EXOG}})
        ids.append(ix)
    need(inputs,'No eligible fitting/validation series')
    return inputs,{'phase':phase,'series_ids':ids,'excluded_series_ids':excluded,
        'last_target_time_exclusive':str(pd.Timestamp(m['history_start'])+pd.Timedelta(hours=end)),
        'last_target_index_exclusive':end,'maximum_target_length':max(len(v['target']) for v in inputs),
        'target_value_source':'past_log.npy only; missing values becomeNaN; truezeros retained',
        'leading_missingness':'Leading missing positions trimmed for training;validation uses fixed672+1488h block.'}

def inference_batches(panel,meter,batch_streams=4):
    m=read(panel/'manifest.json');cat=pd.read_parquet(panel/'catalog.parquet')
    selected=cat.loc[cat.meter.eq(meter)&cat.sequence_eligible]
    y=np.load(panel/'past_log.npy',mmap_mode='r');mask=np.load(panel/'past_mask.npy',mmap_mode='r')
    exog=np.load(panel/'calendar_weather.npy',mmap_mode='r');sites={s:i for i,s in enumerate(m['sites'])}
    for offset in range(0,len(selected),batch_streams):
        part=selected.iloc[offset:offset+batch_streams];inputs=[]
        for r in part.itertuples():
            ix=int(r.series_index);values=y[ix,-CONTEXT:].copy();values[~mask[ix,-CONTEXT:]]=np.nan
            w=exog[sites[r.site_id],-CONTEXT-HORIZON:]
            inputs.append({'target':values,'past_covariates':{c:w[:CONTEXT,j].copy() for j,c in enumerate(EXOG)},
                           'future_covariates':{c:w[CONTEXT:,j].copy() for j,c in enumerate(EXOG)}})
        yield part,inputs
