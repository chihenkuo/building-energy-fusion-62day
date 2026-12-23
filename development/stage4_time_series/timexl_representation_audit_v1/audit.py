"""Frozen-checkpoint signal diagnostics on a fixed64-stream history-only sample."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,datetime
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;EXP=TS/'timexl_numeric_v1'
sys.path.insert(0,str(TS));sys.path.insert(0,str(EXP))
import models
from panel import *
import torch
from neuralforecast import NeuralForecast
torch.set_num_threads(2)
PANEL=TS/'prepared_main/2016-07-01';manifest=read(PANEL/'manifest.json')
cat=pd.read_parquet(PANEL/'catalog.parquet');pool=cat[cat.meter.eq(0)&cat.sequence_eligible]
ids=np.sort(np.random.default_rng(20261010).choice(pool.series_index.to_numpy(),64,replace=False))
catalog=cat.set_index('series_index');y=np.load(PANEL/'past_log.npy',mmap_mode='r');mask=np.load(PANEL/'past_mask.npy',mmap_mode='r')
exog=np.load(PANEL/'calendar_weather.npy',mmap_mode='r');end=manifest['history_hours']
need(manifest['origin']=='2016-07-01 00:00:00' and end==4368,'Unexpected panel')
raw=np.zeros((64,CONTEXT+HORIZON,12,1),dtype='float32')
for j,i in enumerate(ids):
    raw[j,:CONTEXT,0,0]=y[i,end-CONTEXT:end];raw[j,:CONTEXT,1,0]=mask[i,end-CONTEXT:end]
    site=manifest['sites'].index(int(catalog.loc[i,'site_id']))
    raw[j,:CONTEXT,2:,0]=exog[site,end-CONTEXT:end,:]
cols=pd.Index(['y','available_mask']+list(EXOG));records=[];entropy=[];parity={};pins={}
for family in ['TimeXLNumAdapt','MatchedConvReg']:
    job=EXP/'runs/run_v1/main'/f'2016-07-01_{family}_meter0';receipt=read(job/'result.json');verify(receipt['artifact_pins']);pins[str(job/'result.json')]=sha(job/'result.json')
    restored=NeuralForecast.load(path=str(job/'model'));m=restored.models[0];m.eval()
    outputs=[]
    with torch.no_grad():
        for start in range(0,len(ids),16):
            windows=m._normalization({'temporal':torch.from_numpy(raw[start:start+16].copy()),'temporal_cols':cols},0)
            parts=m._parse_windows({'y_idx':0},windows)
            x=torch.cat([parts[4],parts[0]],dim=-1);z=m.network.representations(x)
            component=torch.nn.functional.linear(z,torch.nn.functional.softplus(m.network.raw_weight)/z.shape[1])
            bias=m.network.bias[None,:].expand_as(component)
            total=(component+bias).unsqueeze(-1)
            torch.testing.assert_close(total,m({'insample_y':parts[0],'hist_exog':parts[4]}),rtol=1e-6,atol=1e-7)
            native=m._inv_normalization(total,0).squeeze(-1).numpy();outputs.append(np.maximum(native,0))
            scales=m.scaler.x_scale[:,0,0,0].numpy();means=m.scaler.x_shift[:,0,0,0].numpy()
            for j in range(len(component)):
                cr=float(component[j].square().mean().sqrt());br=float(bias[j].square().mean().sqrt())
                records.append(dict(family=family,series_index=int(ids[start+j]),history_mean=float(means[j]),history_scale=float(scales[j]),
                    history_component_rms_normalized=cr,horizon_bias_rms_normalized=br,
                    component_to_bias_rms_ratio=cr/max(br,1e-12),history_component_rms_log=cr*float(scales[j]),
                    horizon_bias_rms_log=br*float(scales[j])))
            if family=='TimeXLNumAdapt':
                for kernel,segments,prototype in zip([4,8],m.network.convolution_ts(x),m.network.prototypes):
                    distances=(segments.square().sum(-1,keepdim=True)+prototype.square().sum(-1)[None,None,:]-2*segments@prototype.T).clamp_min(0)
                    weights=torch.softmax(-distances,dim=-1);h=-(weights*weights.clamp_min(1e-30).log()).sum(-1)
                    for j in range(len(h)):
                        entropy.append(dict(series_index=int(ids[start+j]),kernel=kernel,mean_attention_entropy=float(h[j].mean()),
                            entropy_effective_count=float(h[j].mean().exp()),mean_max_weight=float(weights[j].max(-1).values.mean())))
    actual=np.concatenate(outputs)
    saved=pd.read_parquet(job/'full_eligible_horizons.parquet');saved=saved[saved.series_index.isin(ids)].sort_values(['series_index','horizon_hour'])
    need(len(saved)==64*HORIZON,'Missing saved predictions');expected=saved.prediction_log.to_numpy().reshape(64,HORIZON)
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
    parity[family]=float(np.max(np.abs(actual-expected)))
f=pd.DataFrame(records);e=pd.DataFrame(entropy);f.to_csv(ROOT/'head_components.csv',index=False);e.to_csv(ROOT/'prototype_attention.csv',index=False)
stats={}
for family,q in f.groupby('family'):
    stats[family]={k:float(q[k].median()) for k in ['history_component_rms_normalized','horizon_bias_rms_normalized','component_to_bias_rms_ratio','history_component_rms_log']}
es=e.groupby('kernel')[['entropy_effective_count','mean_max_weight']].mean().to_dict('index')
for p in [Path(__file__),EXP/'models.py',PANEL/'manifest.json',PANEL/'past_log.npy',PANEL/'past_mask.npy',PANEL/'calendar_weather.npy']:pins[str(p)]=sha(p)
write(ROOT/'summary.json',dict(status='PASS64_STREAMS_TWO_FROZEN_CHECKPOINT_REPLAYS_AND_COMPONENT_DIAGNOSTICS',
    created=datetime.datetime.now().astimezone().isoformat(),sample_streams=64,sample_seed=20261010,series_ids=ids.tolist(),
    origin='2016-07-01',meter=0,horizon_hours=HORIZON,forecast_values_replayed_per_model=64*HORIZON,
    maximum_replay_difference=parity,median_component_diagnostics=stats,mean_attention_by_kernel=es,
    source_pins=pins,new_fits=0,outer_targets_read=False,final_test_read=False,
    limitations=['Single origin/meter and64 sampled streams, not all data.','Head-component magnitudes are descriptive, not causal accuracy attribution.',
        'Small history-head contribution does not mean the forecast ignores history: normalization mean/scale also depend on history.',
        'Attention entropy does not measure prototype explanation faithfulness or forecast utility.','Both models use the original200step native-normalization recipe.']))
print(json.dumps({'medians':stats,'attention':es,'prediction_replay':parity},ensure_ascii=False),flush=True)
