"""Prior-only numerical diagnostics; no model fitting or outer labels."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import torch
from neuralforecast.common._scalers import std_statistics
from panel import *

torch.set_num_threads(1)
root=HERE/'prepared_main/2016-07-01';m=read(root/'manifest.json');verify(m['artifact_pins'])
y=np.load(root/'past_log.npy',mmap_mode='r');mask=np.load(root/'past_mask.npy',mmap_mode='r');cat=pd.read_parquet(root/'catalog.parquet')
rng=np.random.default_rng(20261009);records=[]
for phase,end in [('selector',y.shape[1]-HORIZON),('refit',y.shape[1])]:
    for meter in range(4):
        candidates=[]
        for row in cat.loc[cat.meter.eq(meter)&cat.sequence_eligible].itertuples():
            ix=int(row.series_index);cs=np.r_[0,np.cumsum(mask[ix,:end])]
            starts=np.arange(0,end-CONTEXT,24);last=np.minimum(starts+CONTEXT+HORIZON,end)
            ok=(cs[starts+CONTEXT]>cs[starts])&(cs[last]>cs[starts+CONTEXT])
            candidates.extend((ix,int(t)) for t in starts[ok])
        indices=rng.permutation(len(candidates))[:2048]
        for chunk in range(0,len(indices),64):
            pairs=[candidates[i] for i in indices[chunk:chunk+64]];a=[];b=[]
            for ix,t in pairs:
                z=np.zeros(CONTEXT+HORIZON,dtype='float32');v=np.zeros_like(z);n=min(CONTEXT+HORIZON,end-t)
                z[:n]=y[ix,t:t+n];v[:n]=mask[ix,t:t+n];a.append(z);b.append(v)
            values=torch.from_numpy(np.array(a));available=torch.from_numpy(np.array(b));history_mask=available.clone();history_mask[:,CONTEXT:]=0
            mean,scale=std_statistics(values,history_mask,dim=1)
            standard=(values-mean)/scale;floored=(values-mean)/torch.clamp(scale,min=.1)
            for j,(ix,t) in enumerate(pairs):
                ins=standard[j,:CONTEXT];valid=available[j,:CONTEXT].bool();outs=standard[j,CONTEXT:];outvalid=available[j,CONTEXT:].bool()
                records.append({'phase':phase,'meter':meter,'series_index':ix,'history_start_hour':t,'past_mean':float(mean[j,0]),'past_scale':float(scale[j,0]),
                    'missing_input_hours':int((~valid).sum()),'observed_input_hours':int(valid.sum()),'observed_output_hours':int(outvalid.sum()),
                    'max_abs_scaled_missing_input':float(ins[~valid].abs().max()) if (~valid).any() else 0.,
                    'max_abs_scaled_observed_input':float(ins[valid].abs().max()),
                    'mean_squared_standardized_future_deviation':float((outs[outvalid]**2).mean()),
                    'mean_squared_floor01_future_deviation':float((floored[j,CONTEXT:][outvalid]**2).mean())})
frame=pd.DataFrame(records);dest=HERE/'prior_scaling_diagnostics_v1';dest.mkdir(exist_ok=False);frame.to_csv(dest/'sampled_windows.csv',index=False)
summary=[]
for (phase,meter),g in frame.groupby(['phase','meter']):
    summary.append({'phase':phase,'meter':int(meter),'sampled_windows':len(g),'fraction_scale_below_001':float((g.past_scale<.01).mean()),
        'fraction_missing_input_abs_above100':float((g.max_abs_scaled_missing_input>100).mean()),
        'max_abs_scaled_missing_input':float(g.max_abs_scaled_missing_input.max()),
        'median_future_standardized_deviation_mse':float(g.mean_squared_standardized_future_deviation.median()),
        'max_future_standardized_deviation_mse':float(g.mean_squared_standardized_future_deviation.max()),
        'max_floor01_future_deviation_mse':float(g.mean_squared_floor01_future_deviation.max())})
write(dest/'summary.json',{'status':'COMPLETE_PRIOR_ONLY_WINDOW_NUMERICAL_DIAGNOSTICS','windows':len(frame),'summary':summary,
    'interpretation':'Large normalized placeholders or future deviations are numerical scale diagnostics, not measured prediction errors. Masks protect loss/statistics but native input tensors can still contain scaled missing placeholders.',
    'source_panel_sha256':sha(root/'manifest.json'),'outer_targets_read':False,'model_fits':0})
print(pd.DataFrame(summary).to_string(index=False),flush=True)
