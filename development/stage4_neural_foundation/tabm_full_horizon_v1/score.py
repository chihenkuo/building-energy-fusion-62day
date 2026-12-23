"""Read development labels only after all frozen checkpoint forecasts finish."""
from protocol import *
import numpy as np,pandas as pd
def paired_bootstrap(site,arms=ARMS,seed=20261010):
    counts=site[site.arm==arms[0]].sort_values('site_id')['n'].to_numpy()
    sites=sorted(site.site_id.unique());rng=np.random.default_rng(seed)
    chosen=rng.integers(len(sites),size=(2000,len(sites)));den=counts[chosen].sum(1)
    errors={a:site[site.arm==a].sort_values('site_id').sse.to_numpy() for a in arms}
    ref=errors['lgb_all'];ref_point=np.sqrt(ref.sum()/counts.sum());records=[]
    for a in arms:
        gain=100*(1-np.sqrt(errors[a][chosen].sum(1)/den)/np.sqrt(ref[chosen].sum(1)/den))
        records.append({'arm':a,'reference':'lgb_all','point_gain_pct':100*(1-np.sqrt(errors[a].sum()/counts.sum())/ref_point),'lower95_pct':float(np.quantile(gain,.025)),'upper95_pct':float(np.quantile(gain,.975))})
    return pd.DataFrame(records)
def main():
    release=read(H/'release.json');verify(release['pins']);done=read(H/'prediction_completion.json')
    need(done['release_sha256']==sha(H/'release.json') and len(done['meters'])==4,'Incomplete predictions')
    for entry in done['meters']:
        folder=H/'predictions'/f"meter{entry['meter']}";need(sha(folder/'completion.json')==entry['sha256'],'Changed receipt')
        receipt=read(folder/'completion.json');need(sha(folder/'predictions.parquet')==receipt['predictions_sha256'],'Changed predictions')
    outdir=H/'results';outdir.mkdir(exist_ok=False);rows=[];sites=[];streams=[];seen_counts=[]
    for meter in range(4):
        pred=pd.read_parquet(H/'predictions'/f'meter{meter}/predictions.parquet')
        filters=[('timestamp','>=',pd.Timestamp(START)),('timestamp','<',pd.Timestamp(END)),('meter','==',meter)]
        raw=pd.concat([pd.read_parquet(path,columns=['original_row_id','building_id','meter','site_id','timestamp','meter_reading'],filters=filters) for path in CACHES],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        keys=['original_row_id','building_id','meter','site_id','timestamp'];pd.testing.assert_frame_equal(raw[keys],pred[keys],check_exact=True)
        need(raw.timestamp.ge(START).all() and raw.timestamp.lt(END).all(),'Wrong score dates')
        y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64');need(np.isfinite(y).all() and (y>=0).all(),'Invalid labels')
        base=NF/'scaling_v1/prepared_v1'/f'meter{meter}';old_sample=pd.read_parquet(base/'eval_metadata.parquet');train=pd.read_parquet(base/'train_metadata.parquet')
        sampled=pred.original_row_id.isin(old_sample.original_row_id).to_numpy();seen=pred.building_id.isin(train.building_id).to_numpy()
        hours=((pred.timestamp-pd.Timestamp(START)).dt.total_seconds()/3600).to_numpy();need(((hours>=0)&(hours<1488)).all(),'Wrong horizon')
        masks={'all':np.ones(len(pred),dtype=bool),'zero':y==0,'positive':y>0,'old_sample':sampled,'sample_excluded':~sampled,'seen_stream':seen,'unseen_stream':~seen,'first_7_days':hours<168,'days_8_28':(hours>=168)&(hours<672),'days_29_62':hours>=672,'clean_evaluation':pred.building_id.ne(1099).to_numpy()}
        seen_counts.append({'meter':meter,'rows':len(pred),'old_sample':int(sampled.sum()),'unseen_stream_rows':int((~seen).sum())})
        for a in ARMS:
            se=(pred[a].to_numpy(dtype='float64')-y)**2;need(np.isfinite(se).all(),'Nonfinite squared error')
            for stratum,mask in masks.items():
                n=int(mask.sum());rows.append({'meter':meter,'arm':a,'stratum':stratum,'n':n,'sse':float(se[mask].sum()),'rmsle':float(np.sqrt(se[mask].mean())) if n else None})
            grouped=pd.DataFrame({'site_id':pred.site_id,'building_id':pred.building_id,'se':se}).groupby(['site_id','building_id']).se.agg(['size','sum']).reset_index().rename(columns={'size':'n','sum':'sse'})
            grouped['meter']=meter;grouped['arm']=a;streams.append(grouped)
        event('SCORED_METER',meter=meter,rows=len(pred))
    df=pd.DataFrame(rows);df.to_csv(outdir/'per_meter_strata.csv',index=False)
    pooled=df.groupby(['arm','stratum'])[['n','sse']].sum().reset_index();pooled['rmsle']=np.sqrt(pooled.sse/pooled.n.replace(0,np.nan));pooled.to_csv(outdir/'pooled_strata.csv',index=False)
    stream=pd.concat(streams,ignore_index=True);stream['rmsle']=np.sqrt(stream.sse/stream.n);stream.to_csv(outdir/'stream_errors.csv',index=False)
    site=stream.groupby(['arm','site_id'])[['n','sse']].sum().reset_index();site.to_csv(outdir/'site_errors.csv',index=False)
    ci=paired_bootstrap(site);ci.to_csv(outdir/'paired_site_bootstrap.csv',index=False)
    overall=pooled[pooled.stratum=='all'].merge(stream.groupby('arm').rmsle.mean().rename('macro_stream_rmsle'),on='arm',validate='one_to_one').merge(ci,on='arm',validate='one_to_one')
    overall.to_csv(outdir/'overall.csv',index=False)
    for a in ARMS:
        sub=pooled[pooled.arm==a].set_index('stratum');total=sub.loc['all']
        for partition in [['zero','positive'],['old_sample','sample_excluded'],['seen_stream','unseen_stream'],['first_7_days','days_8_28','days_29_62']]:
            need(int(sub.loc[partition,'n'].sum())==int(total.n),'Wrong partition counts')
            np.testing.assert_allclose(sub.loc[partition,'sse'].sum(),total.sse,rtol=1e-12)
    summary={'status':'COMPLETE_FULL_62_DAY_FROZEN_CHECKPOINT_DEVELOPMENT_EVALUATION','release_sha256':sha(H/'release.json'),'rows':int(overall.iloc[0].n),'start':START,'end_exclusive':END,'new_fits':0,'models_per_meter':5,'arms':ARMS,'observed_future_weather':True,'scope':release['scope'],'limitations':[release['development_reuse'],'Bootstrap resamples sites conditional on these fitted models; exploratory, no multiple-comparison adjustment.','Forecast origin is June3; scores cannot be directly ranked against June1 primary experiments.','No retraining on all eligible rows: each full-target model used65536 sampled training rows; positive models use their positive subset.'],'seen_counts':seen_counts,'overall':overall.to_dict('records'),'pins':{str(p):sha(p) for p in outdir.glob('*.csv')}}
    write(outdir/'summary.json',summary)
    lines=['TabM與LightGBM完整62天開發驗證','固定預測起點2016-06-03；預測至2016-08-03結束。','既有抽樣訓練模型直接推論；本次沒有重新訓練或重新選擇融合比例。',f"評估全部{summary['rows']:,}筆觀測列，原8192筆抽樣評估包含其中。",'']
    for r in overall.to_dict('records'):lines.append(f"{r['arm']}: RMSLE {r['rmsle']:.6f}; 相對匹配LightGBM改善{r['point_gain_pct']:.3f}%; 探索性95%區間[{r['lower95_pct']:.3f}, {r['upper95_pct']:.3f}]%。")
    lines+=['','限制：這是既有開發資料的全量延伸，不是獨立最終測試；包含先前選模所用樣本。','起點與主要June1/July1/August1實驗不同，不能直接混排。使用觀測未來天氣，不能直接視為部署天氣預報情境。','所有融合比例固定；需另查看零負載、後半段、未見stream與各site結果，再決定是否投入全量重新訓練。']
    (outdir/'TabM完整區間驗證_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');event('COMPLETE_FULL_HORIZON_SCORE',rows=summary['rows'])
if __name__=='__main__':main()
