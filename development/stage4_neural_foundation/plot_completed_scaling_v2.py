"""Authenticate existing sampled-screen outputs and draw two supplemental figures."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,math,statistics

P=Path(__file__).resolve().parent
R=P/'scaling_complete_review_v1'
OUT=P/'scaling_scientific_figures_v2'
verified={}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify(p,h):
    p=str(Path(p).resolve())
    if p in verified:assert verified[p]==h;return
    assert sha(p)==h,'Changed evidence: '+p
    verified[p]=h
def csv_rows(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    assert not OUT.exists(),'Preserve existing figure generation'
    summary=read(R/'summary.json');verify(R/'summary.json',sha(R/'summary.json'))
    assert summary['status']=='PASS108_COMPLETED_SCREEN_PREDICTION_METRIC_AND_NESTED_COHORT_REPLAY'
    assert summary['jobs']==108 and summary['complete_model_size_configurations']==27
    assert not summary['independent_final_test'] and not summary['primary_promoted']
    assert sha(P/'audit_scaling_complete.py')==summary['script_sha256']=='611b26efa76b553f72d5d9296642e067e272502404c490b2ec1a443c940d8181'
    for p,h in summary['pins'].items():verify(p,h)
    for rel in ['prepared_v1','scaling_v1/prepared_v1']:
        for p,h in read(P/rel/'manifest.json')['artifact_pins'].items():verify(p,h)
    inputs={name:sha(R/name) for name in ['comparison.csv','per_meter.csv','pooled_strata.csv','per_meter_strata.csv']}
    for name,h in inputs.items():verify(R/name,h)
    comparison=csv_rows('comparison.csv');per=csv_rows('per_meter.csv');strata=csv_rows('pooled_strata.csv')
    assert len(comparison)==27 and len(per)==108
    bykey={(r['family'],int(r['train_rows_per_meter']),int(r['meter'])):r for r in per}
    assert len(bykey)==108
    import pyarrow.parquet as pq
    receipt_keys=set();checkpoint_receipts=0
    for rel,expected in [('gpu_v1/summary.json',44),('cpu_recovery_v2/matched_summary.json',16),
            ('scaling_v1/summary.json',40),('cpu_recovery_v2/scaling_summary.json',8)]:
        source=read(P/rel);assert len(source['results'])==expected
        for job in source['results']:
            assert job['status']=='COMPLETE'
            folder=Path(job['path']);verify(folder/'result.json',job['result_sha256']);r=read(folder/'result.json')
            key=(job['family'],int(job['size']),int(job['meter']));assert key not in receipt_keys;receipt_keys.add(key)
            verify(folder/'predictions.parquet',r['predictions_sha256'])
            assert pq.read_metadata(folder/'predictions.parquet').num_rows==2048
            row=bykey[key];assert int(row['evaluation_rows'])==2048
            assert math.isclose(float(row['rmsle']),r['metrics']['rmsle'],rel_tol=1e-12)
            assert math.isclose(float(row['sse']),r['metrics']['rmsle']**2*2048,rel_tol=1e-12)
            if (folder/'training_curve.json').exists():
                assert r['details']['checkpoint_roundtrip_exact'];checkpoint_receipts+=1
    assert receipt_keys==set(bykey)
    for row in comparison:
        group=[r for r in per if r['family']==row['family'] and r['train_rows_per_meter']==row['train_rows_per_meter']]
        assert len(group)==4 and {int(r['meter']) for r in group}=={0,1,2,3}
        assert int(row['evaluation_rows'])==8192
        assert math.isclose(math.sqrt(sum(float(r['sse']) for r in group)/8192),float(row['equal_meter_pooled_rmsle']),rel_tol=1e-12)
    raw_strata=csv_rows('per_meter_strata.csv')
    for row in strata:
        group=[r for r in raw_strata if all(r[k]==row[k] for k in ['family','train_rows_per_meter','stratum'])]
        # The prior review omits meter strata with zero observations.
        assert 1<=len(group)<=4 and len({int(r['meter']) for r in group})==len(group)
        n=sum(int(r['n']) for r in group);sse=sum(float(r['sse']) for r in group)
        assert n==int(row['n']) and math.isclose(sse,float(row['sse']),rel_tol=1e-12)
        assert math.isclose(math.sqrt(sse/n),float(row['rmsle']),rel_tol=1e-12)
    for p,h in verified.items():assert sha(p)==h
    OUT.mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8})
    names={'tabfm':'TabFM 1.0.0','tabicl':'TabICLv2','tabpfn_v2':'TabPFN v2','tabm':'TabM','ft_transformer':'FT-Transformer',
        'lightgbm':'LightGBM','xgboost':'XGBoost','mlp':'MLP','resnet':'ResNet'}
    colors={'tabfm':'#356E9A','tabicl':'#B97732','tabpfn_v2':'#78834B','tabm':'#356E9A',
        'ft_transformer':'#AA667C','lightgbm':'#333333','xgboost':'#B97732','mlp':'#78834B','resnet':'#8167A9'}
    styles=['o','s','^','D','v','P']
    def save(fig,stem):
        for ext in ['png','svg','pdf']:fig.savefig(OUT/(stem+'.'+ext),dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.8,4.0),layout='constrained')
    panels=[['tabfm','tabicl','tabpfn_v2','lightgbm'],['tabm','ft_transformer','mlp','resnet','lightgbm','xgboost']]
    for panel,(ax,families) in enumerate(zip(axes,panels)):
        for index,family in enumerate(families):
            group=sorted([r for r in comparison if r['family']==family and (panel==1 or int(r['train_rows_per_meter'])<=4096)],key=lambda r:int(r['train_rows_per_meter']))
            ax.plot([int(r['train_rows_per_meter']) for r in group],[float(r['equal_meter_pooled_rmsle']) for r in group],
                marker=styles[index],color=colors[family],label=names[family],lw=1,ms=4,
                ls='--' if family=='lightgbm' else '-')
        ax.set_xscale('log',base=2)
        ticks=[512,2048,4096] if panel==0 else [512,4096,65536]
        ax.set_xticks(ticks,[f'{n:,}' for n in ticks]);ax.tick_params(axis='x',labelsize=9)
        ax.set_xlabel('Training rows per meter');ax.set_ylabel('Equal-meter pooled RMSLE')
        ax.set_ylim(1.28,2.18);ax.grid(color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
        ax.set_title('a  Tabular foundation context' if panel==0 else 'b  Neural and tree sample size',loc='left',fontsize=10)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False,fontsize=9,handlelength=1.4,columnspacing=.9)
    save(fig,'sampled_tabular_scaling')
    data={(r['family'],r['stratum']):r for r in strata if int(r['train_rows_per_meter'])==65536}
    selected=[]
    for stratum in ['positive','zero']:
        a=data['lightgbm',stratum];b=data['tabm',stratum]
        assert int(a['n'])==int(b['n'])
        selected.append(dict(stratum=stratum,n=int(a['n']),lightgbm_rmsle=float(a['rmsle']),tabm_rmsle=float(b['rmsle']),
            lightgbm_sse=float(a['sse']),tabm_sse=float(b['sse']),tabm_minus_lightgbm_sse=float(b['sse'])-float(a['sse'])))
    assert sum(r['n'] for r in selected)==8192
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.1),layout='constrained')
    ax=axes[0];x=[0,1]
    ax.bar([n-.17 for n in x],[r['lightgbm_rmsle'] for r in selected],width=.32,color='#777777',label='LightGBM')
    ax.bar([n+.17 for n in x],[r['tabm_rmsle'] for r in selected],width=.32,color='#356E9A',label='TabM')
    ax.set_xticks(x,[f'{r["stratum"].capitalize()}\nn = {r["n"]:,}' for r in selected]);ax.set_ylabel('Stratum RMSLE')
    ax.set_ylim(0,2.75);ax.set_title('a  Errors by observed demand',loc='left',fontsize=10)
    ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
    ax=axes[1];values=[r['tabm_minus_lightgbm_sse'] for r in selected]
    ax.bar(x,values,color=['#78834B' if v<0 else '#B97732' for v in values],width=.55)
    for n,v in enumerate(values):ax.annotate(f'{v:+,.1f}',(n,v),xytext=(0,7 if v>=0 else -7),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
    ax.axhline(0,color='#555555',lw=.8);ax.set_xticks(x,['Positive','Zero'])
    ax.set_ylim(min(values)*1.28,max(values)*1.3);ax.set_ylabel('TabM minus LightGBM log-space SSE')
    ax.set_title('b  Excess squared error',loc='left',fontsize=10);ax.grid(axis='y',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
    save(fig,'sampled_tabular_demand_error_decomposition')
    with (OUT/'tabm_lgb65536_demand_decomposition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    for name in inputs:(OUT/name).write_bytes((R/name).read_bytes())
    captions={
        'sampled_tabular_scaling':'Sampled tabular development screens across 27 model/sample-size configurations and 108 completed meter jobs. Training ends 19 May 2016;20 May–2 June supplies early stopping and3–30 June supplies 8,192 evaluation rows, 2,048 per meter. Lines connect observed configurations only. Foundation context is at most 4,096 rows per meter; neural/tree screens extend to 65,536. Equal-meter sampling differs from the main 1,488-hour forecasting protocol and original population prevalence. One seed and reused development rows preclude independent or cross-dataset conclusions. No uncertainty interval is shown.',
        'sampled_tabular_demand_error_decomposition':'TabM and LightGBM at 65,536 training rows per meter on the same sampled development evaluation. Panel a shows log-space RMSLE among 6,906 positive and 1,286 zero-demand rows. Panel b shows TabM minus LightGBM squared-error sums; positive values indicate greater TabM error. Zero-demand excess offsets the positive-demand reduction. Observed demand is used for retrospective analysis only, not as a prediction input. This is a different sampled protocol from the main long-horizon forecasts and does not establish a causal mechanism.'}
    write(OUT/'captions.json',captions)
    write(OUT/'manifest.json',dict(status='AUTHENTICATED108_JOB_SAMPLED_TABULAR_FIGURES_PENDING_VISUAL_QA_AND_SUPPLEMENT_INTEGRATION',
        time=datetime.now().astimezone().isoformat(),source_pins=verified,source_csv_pins=inputs,
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},code_sha256=sha(__file__),
        jobs=108,configurations=27,parquet_footer_row_checks=108,checkpoint_parity_receipts=checkpoint_receipts,
        independently_recomputed_aggregation=True,independently_replayed_predictions=False,
        independently_rechecked_nested_sample_identities=False,new_target_decoding=False,new_fits=0,
        figures=2,main_protocol_comparable=False,independent_accuracy=False,model_selection=False,
        visual_qa_complete=False,manuscript_updated=False))
    print(json.dumps(dict(status='TWO_REAL_SAMPLED_TABULAR_FIGURES_PENDING_VISUAL_QA',verified_files=len(verified),
        jobs=108,configurations=27,output=str(OUT)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
