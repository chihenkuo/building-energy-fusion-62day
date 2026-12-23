"""Prior-only candidate-window scaling audit, not a replay of sampled batches."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,inspect,datetime
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;sys.path.insert(0,str(TS))
from panel import *
import torch
from neuralforecast.common._scalers import std_statistics
from neuralforecast.common._base_model import BaseModel
torch.set_num_threads(2)
PANEL=TS/'prepared_main/2016-07-01'
JOB=TS/'timexl_numeric_v1/runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0'
m=read(PANEL/'manifest.json');receipt=read(JOB/'result.json')
need(m['origin']=='2016-07-01 00:00:00','Unexpected panel')
sources=[PANEL/'manifest.json',PANEL/'catalog.parquet',PANEL/'past_log.npy',PANEL/'past_mask.npy',
    JOB/'result.json',JOB/'selection_curve.jsonl',Path(inspect.getfile(std_statistics)),Path(inspect.getfile(BaseModel)),Path(__file__)]
for p in sources[1:4]:need(sha(p)==m['artifact_pins'][str(p)],'Changed panel history')
y=np.load(PANEL/'past_log.npy',mmap_mode='r');mask=np.load(PANEL/'past_mask.npy',mmap_mode='r')
catalog=pd.read_parquet(PANEL/'catalog.parquet');selected=catalog[catalog.meter.eq(0)&catalog.sequence_eligible]
end=m['history_hours']-HORIZON;start_date=pd.Timestamp(m['history_start']);cutoff=start_date+pd.Timedelta(hours=end)
need(cutoff==pd.Timestamp('2016-04-30'),'Wrong inner training cutoff')
full_starts=np.arange(0,end-CONTEXT-HORIZON+1,24);padded_starts=np.arange(0,end-CONTEXT+1,24)
records=[];eligible_ids=[]
for r in selected.itertuples():
    idx=int(r.series_index);observed=mask[idx].astype(bool);cumulative=np.r_[0,np.cumsum(observed)]
    valid=(cumulative[full_starts+CONTEXT]-cumulative[full_starts]>0)&(cumulative[full_starts+CONTEXT+HORIZON]-cumulative[full_starts+CONTEXT]>0)
    if not(valid.any() and observed[end-CONTEXT:end].any() and observed[end:].any()):continue
    eligible_ids.append(idx)
    # Match right padding of the library; padding is never considered observed.
    yy=np.pad(np.array(y[idx,:end],dtype=np.float32),(0,HORIZON));mm=np.pad(np.array(mask[idx,:end],dtype=np.float32),(0,HORIZON))
    positions=padded_starts[:,None]+np.arange(CONTEXT+HORIZON)[None,:]
    values=yy[positions];available=mm[positions]
    keep=(available[:,:CONTEXT].sum(1)>0)&(available[:,CONTEXT:].sum(1)>0)
    values=values[keep];available=available[keep];starts=padded_starts[keep]
    x=torch.from_numpy(values[:,:,None,None]);tm=torch.from_numpy(available[:,:,None,None].copy());tm[:,CONTEXT:]=0
    shift,scale=std_statistics(x,tm,dim=1)
    mu=shift[:,0,0,0].numpy().astype('float64');sc=scale[:,0,0,0].numpy().astype('float64')
    ins=np.where(available[:,:CONTEXT]>0,values[:,:CONTEXT],np.nan).astype('float64')
    spread=np.nanmax(ins,axis=1)-np.nanmin(ins,axis=1)
    target=values[:,CONTEXT:].astype('float64');take=available[:,CONTEXT:]>0
    unscaled=np.sum(np.where(take,(target-mu[:,None])**2,0),axis=1);counts=take.sum(1)
    native_sse=unscaled/sc**2;floor_sse=unscaled/np.maximum(sc,.1)**2
    for k,st in enumerate(starts):
        records.append(dict(series_index=idx,start_hour=int(st),context_observed=int((available[k,:CONTEXT]>0).sum()),
            horizon_observed=int(counts[k]),partially_padded=bool(st+CONTEXT+HORIZON>end),
            context_range=float(spread[k]),context_mean=float(mu[k]),native_scale=float(sc[k]),
            constant_observed_context=bool(spread[k]==0),native_scale_below_1e4=bool(sc[k]<1e-4),
            raw_log_sse=float(unscaled[k]),native_mean_predictor_sse=float(native_sse[k]),floor_mean_predictor_sse=float(floor_sse[k])))
need(len(eligible_ids)==receipt['details']['selection_training_series']==1283,'Eligibility does not match fitted job')
f=pd.DataFrame(records);need(len(f)>0 and np.isfinite(f.select_dtypes('number')).all().all(),'Invalid audit values')
need((f.start_hour+CONTEXT<end).all(),'Empty or future training target window')
f.to_csv(ROOT/'candidate_windows.csv',index=False)
f.nlargest(30,'native_mean_predictor_sse').to_csv(ROOT/'largest_normalized_error_windows.csv',index=False)
tiny=f.native_scale<1e-4;constant=f.constant_observed_context
total=float(f.native_mean_predictor_sse.sum());n=int(f.horizon_observed.sum())
stats=dict(eligible_series=len(eligible_ids),candidate_windows=len(f),partially_padded_windows=int(f.partially_padded.sum()),
    observed_target_occurrences=n,constant_context_windows=int(constant.sum()),tiny_scale_windows=int(tiny.sum()),
    constant_with_tiny_scale_windows=int((constant&tiny).sum()),
    tiny_scale_window_pct=100*float(tiny.mean()),tiny_scale_fraction_of_normalized_sse=float(f.loc[tiny,'native_mean_predictor_sse'].sum()/total),
    native_mean_predictor_normalized_mse=total/n,
    floor01_mean_predictor_normalized_mse=float(f.floor_mean_predictor_sse.sum()/n),
    raw_log_mean_predictor_mse=float(f.raw_log_sse.sum()/n),
    scale_quantiles={str(q):float(f.native_scale.quantile(q)) for q in [0,.001,.01,.1,.5,.99,1]})
summary=dict(status='PASS_PRIOR_ONLY_1283_SERIES_CANDIDATE_WINDOW_SCALING_AUDIT',created=datetime.datetime.now().astimezone().isoformat(),
    selector_training_end_exclusive=str(cutoff),outer_origin=m['origin'],statistics=stats,source_pins={str(p):sha(p) for p in sources},
    candidate_enumeration='Same selected1283 series,24hour stride,672context,1488horizon,right zero padding and at least1 observed input/output.',
    diagnostic='Historical-window mean predictor, equivalent to zero normalized forecast; count-weighted enumeration, NOT actual model errors or sampled optimizer batches.',
    limitations=['Single main-origin meter0 selector, not all models/datasets.','Target-only scalar diagnostic; not a bitwise replay of multichannel tensor reduction layouts.','Floor0.1 is an existing conditioning control, not a tuned or novel method.','Large normalized errors suggest a mechanism, but this does not attribute the logged epoch loss exactly.'],
    new_model_fits=0,outer_target_arrays_read=False,final_test_read=False,normalized_mse_not_forecast_accuracy=True)
write(ROOT/'summary.json',summary)
text=['TimeXL 數值改作：歷史訓練窗標準化診斷','',
    '範圍：2016-07-01 起點、電表類型0的 selector。只讀該起點之前的歷史陣列；訓練目標截止2016-04-30之前。',
    f"核對到 {stats['eligible_series']} 條訓練序列、{stats['candidate_windows']} 個可用候選窗；包含依原套件規則在尾端補零但不計入觀測的視窗。",
    f"原生縮放尺度小於1e-4：{stats['tiny_scale_windows']} 個窗（{stats['tiny_scale_window_pct']:.4f}%）。其中觀測輸入完全相同：{stats['constant_with_tiny_scale_windows']} 個。",
    f"這些小尺度視窗占歷史均值預測器之正規化誤差平方和 {100*stats['tiny_scale_fraction_of_normalized_sse']:.6f}%。",
    f"歷史均值預測器的加權正規化MSE：原生 {stats['native_mean_predictor_normalized_mse']:.6g}；尺度下限0.1 {stats['floor01_mean_predictor_normalized_mse']:.6g}。",
    '', '這是對候選訓練窗的數值條件診斷，不是模型準確度，也不是對實際抽樣batch或epoch損失的精確重播。',
    '既有標準化程式把精確等於零的標準差改成1，但極小的非零標準差只加1e-6；常數輸入的浮點數均值誤差也可能導致極小非零值。',
    '此結果用於決定是否需要將既有scale floor對照加入數值模型，不能直接宣稱前處理已改善外部預測。原始與800步實驗不作修改。']
(ROOT/'歷史訓練窗標準化診斷.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps(stats,ensure_ascii=False),flush=True)
