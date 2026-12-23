"""Matched warm CPU inference, loaded checkpoints, no target loading or refitting."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,time,json,platform,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent;NF=HERE.parent
sys.path.insert(0,str(NF));sys.path.insert(0,str(NF/'cpu_recovery_v2'))
from common import read,write,sha,need,Preprocessor
from models_v2 import make_neural,mixed_frame
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import psutil
torch.set_num_threads(2);torch.set_num_interop_threads(1)
need(not (HERE/'summary.json').exists(),'Completed benchmark exists; preserve it')
pins={};timings=[];cost=[];parity=[];started=time.time()
def register(path):
    pins[str(path)]=sha(path)
    return path
done=read(register(NF/'tabm_hurdle_v1/prediction_completion.json'))
release=read(register(NF/'tabm_hurdle_v1/release.json'))
scores=pd.read_csv(register(NF/'tabm_hurdle_review_v1/comparison.csv'))
need(sha(NF/'tabm_hurdle_v1/release.json')==done['release_sha256'],'Changed release')
for name in ['common.py','cpu_recovery_v2/models_v2.py']:
    path=NF/name;register(path);need(sha(path)==release['pins'][str(path)],'Changed adapter')
for meter in range(4):
    root=NF/'tabm_hurdle_v1/runs'/f'meter{meter}'
    tree=NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'
    base=NF/'scaling_v1/prepared_v1'/f'meter{meter}'
    item=next(x for x in done['results'] if x['meter']==meter)
    receipt=read(register(root/'result.json'));old=read(register(tree/'result.json'))
    need(sha(root/'result.json')==item['result_sha256'],'Changed completed receipt')
    for folder,r in [(root,receipt),(tree,old)]:
        need(sha(register(folder/'predictions.parquet'))==r['predictions_sha256'],'Changed predictions')
    state=read(register(root/'preprocessing.json'))
    need(state==read(register(tree/'preprocessing.json')),'Different preprocessing')
    pre=Preprocessor();pre.columns=state['columns'];pre.cats=state['categoricals'];pre.nums=state['numericals'];pre.vocab=state['vocab']
    for key in ['median','mean','std']:setattr(pre,key,np.array(state[key],dtype='float32'))
    fp=register(base/'eval_features.parquet');mp=register(base/'eval_metadata.parquet')
    for path in [fp,mp]:need(sha(path)==release['pins'][str(path)],'Changed evaluation input')
    x=pd.read_parquet(fp);meta=pd.read_parquet(mp)
    need(len(x)==2048 and meta.timestamp.lt('2016-07-01').all(),'Unexpected evaluation cohort')
    expected=pd.read_parquet(root/'predictions.parquet');tp=pd.read_parquet(tree/'predictions.parquet')
    pd.testing.assert_frame_equal(expected[meta.columns],meta);pd.testing.assert_frame_equal(tp[meta.columns],meta)
    tpath=register(tree/'model.txt');npath=register(root/'tabm_all/model.pt')
    booster=lgb.Booster(model_str=tpath.read_text(encoding='utf8'))
    loaded=torch.load(npath,map_location='cpu',weights_only=True)
    need(loaded['family']=='tabm','Wrong model family')
    model=make_neural('tabm',loaded['n_num'],loaded['cardinalities']).cpu()
    model.load_state_dict(loaded['state_dict'],strict=True);model.eval()
    def predict_tree(arrays):
        frame=mixed_frame(arrays)
        columns=list(frame.select_dtypes('category'))
        need(len(columns)==len(booster.pandas_categorical),'Categorical contract')
        for col,categories in zip(columns,booster.pandas_categorical):
            frame[col]=pd.Categorical(frame[col].astype(int),categories=categories)
        return np.maximum(booster.predict(frame,num_threads=2),0)
    def predict_tabm(arrays):
        tensors=tuple(torch.from_numpy(v) for v in arrays);parts=[]
        with torch.inference_mode():
            for i in range(0,len(x),256):
                raw=model(*(v[i:i+256] for v in tensors)).mean(dim=1)
                parts.append(raw[:,0].numpy()*loaded['target_std']+loaded['target_mean'])
        return np.maximum(np.concatenate(parts),0)
    def predict(arm):
        arrays=pre.transform(x)
        if arm=='lgb_all':return predict_tree(arrays)
        if arm=='tabm_cpu':return predict_tabm(arrays)
        return .5*(predict_tree(arrays)+predict_tabm(arrays))
    arms=['lgb_all','tabm_cpu','half_lgb_tabm']
    for arm in arms:
        result=predict(arm);target=tp.prediction_log.to_numpy() if arm=='lgb_all' else expected[arm].to_numpy()
        np.testing.assert_allclose(result,target,rtol=1e-7,atol=1e-7)
        parity.append({'meter':meter,'arm':arm,'rows':len(x),'max_absolute_error':float(np.max(np.abs(result-target)))})
    # Above parity calls also warm the checkpoints. Rotated interleaving limits order bias.
    for repeat in range(9):
        order=arms[repeat%3:]+arms[:repeat%3]
        for arm in order:
            timer=time.perf_counter();result=predict(arm);elapsed=time.perf_counter()-timer
            need(np.isfinite(result).all(),'Nonfinite replay')
            timings.append({'meter':meter,'arm':arm,'repeat':repeat,'seconds':elapsed,'rows':len(x)})
    ltime=old['details']['fit_and_validation_seconds'];ntime=receipt['details']['tabm_all']['fit_and_validation_seconds']
    parameter_count=sum(p.numel() for p in model.parameters())
    for arm,seconds,size,parameters in [('lgb_all',ltime,tpath.stat().st_size,None),('tabm_cpu',ntime,npath.stat().st_size,parameter_count),('half_lgb_tabm',ltime+ntime,tpath.stat().st_size+npath.stat().st_size,parameter_count)]:
        cost.append({'meter':meter,'arm':arm,'component_fit_validation_seconds':seconds,'model_artifact_bytes':size,'tabm_parameter_count':parameters,'shared_preprocessor_bytes':(root/'preprocessing.json').stat().st_size})
    print('METER_COMPLETE',meter,flush=True)
df=pd.DataFrame(timings);cf=pd.DataFrame(cost)
df.to_csv(HERE/'timing_repetitions.csv',index=False);cf.to_csv(HERE/'component_cost.csv',index=False)
group=df.groupby(['meter','arm']).seconds.agg(['median','min','max']).reset_index();group.to_csv(HERE/'per_meter_latency.csv',index=False)
total=group.groupby('arm')['median'].sum().rename('sum_four_meter_median_seconds').reset_index()
total=total.merge(cf.groupby('arm')[['component_fit_validation_seconds','model_artifact_bytes','shared_preprocessor_bytes']].sum().reset_index(),on='arm',validate='one_to_one')
total=total.merge(scores[scores.stratum=='all'][['arm','rmsle']],on='arm',validate='one_to_one')
need(len(total)==3 and len(parity)==12 and len(df)==108,'Incomplete benchmark')
reference=total.set_index('arm').loc['lgb_all']
total['latency_ratio_to_lgb']=total.sum_four_meter_median_seconds/reference.sum_four_meter_median_seconds
total['fit_time_ratio_to_lgb']=total.component_fit_validation_seconds/reference.component_fit_validation_seconds
total['rmsle_gain_pct_vs_lgb']=100*(1-total.rmsle/reference.rmsle)
total.to_csv(HERE/'cost_accuracy.csv',index=False)
register(Path(__file__))
limits=['One CPU host with other training processes active; latency observations are not dedicated-host throughput or p95 service guarantees.',
 'Warm inference includes shared preprocessing, tensor/frame creation, model execution and blend; excludes file I/O, checkpoint loading, raw weather assembly and network transfer.',
 'Fit costs are sums of recorded earlier runs, not retrained or timing-matched; no power, energy, carbon or GPU efficiency claim.',
 'Artifact bytes are checkpoint encoding sizes, not RAM footprints or directly comparable parameter counts.',
 'Accuracy belongs to the previously reused8192-row development cohort; no targets read here, no new accuracy experiment or final-test claim.',
 'The full-data foundation-model hybrid is not benchmarked by this TabM comparison.']
write(HERE/'summary.json',{'status':'PASS12_CHECKPOINT_PREDICTION_REPLAYS_108_TIMED_BATCHES','started_unix':started,'finished_unix':time.time(),'CPU_threads':2,'torch_interop_threads':1,'logical_CPUs':psutil.cpu_count(),'platform':platform.platform(),'versions':{k:importlib.metadata.version(k) for k in ['torch','tabm','lightgbm','numpy','pandas']},'parity':parity,'cost_accuracy':total.to_dict('records'),'timing_scope':limits,'new_fits':0,'target_files_read':False,'pins':pins})
lines=['LightGBM–TabM 融合的準確度與成本查核','日期：2026-10-10','','已重新載入4類電表的8個模型，12組預測重現通過，並完成108次推論測量。未重新訓練，也未讀取評估標籤。','','相同8192筆開發樣本；各電表各2048筆。推論時間為4類電表各自9次測量中位數的總和，包含前處理及融合，不包含讀檔和載入模型。']
for r in total.to_dict('records'):
    lines.append(f"{r['arm']}: RMSLE {r['rmsle']:.6f}；推論 {r['sum_four_meter_median_seconds']:.3f} 秒；既有元件訓練與驗證合計 {r['component_fit_validation_seconds']/60:.2f} 分；模型檔 {r['model_artifact_bytes']/1024**2:.2f} MiB。")
blend=total.set_index('arm').loc['half_lgb_tabm']
lines+=['',f"各半融合相對 LightGBM：誤差改善 {blend.rmsle_gain_pct_vs_lgb:.2f}%；本機批次推論時間為 {blend.latency_ratio_to_lgb:.2f} 倍；既有元件擬合時間合計為 {blend.fit_time_ratio_to_lgb:.2f} 倍。",'收益的95%探索性區間仍為 -0.096% 至 3.697%，不能以點估計當成確定收益。零負載誤差較差的限制亦須保留。','','研究決策','保留固定各半作為後续融合的強對照；目前不以單次2.21%點估計直接取代LightGBM。若新的條件權重能改善準確度，還須測量整套系統，而不能只報權重網路的低延遲。','離線訓練成本與線上推論成本分開討論；本次沒有實測耗電，不能稱為節能或低碳模型。','本機仍有其他訓練程序，時間僅為共享主機的實測；不代表部署SLA。模型檔格式不同，檔案大小不代表運行記憶體。','本次只比較抽樣TabM分支，不能套用到Chronos、TimesFM的完整融合系統。']
(HERE/'融合準確度與計算成本_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(total.to_string(index=False));print('PASS12_CHECKPOINT_PREDICTION_REPLAYS_108_TIMED_BATCHES')
