"""Choose the article's fixed primary method using already exposed development.

This is a method commitment, not a complete runnable source-access release.
It prevents pending benchmarking and future-year scores from changing the main
candidate. It does not authorize opening reserved outcomes.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import datetime
import json,hashlib
import numpy as np
import pandas as pd
from confirmatory_fusion_v1 import half_hurdle_equal4
from frozen_analysis_v1 import validate
H=Path(__file__).resolve().parent;R=H.parent;TS=R/'stage4_time_series'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)

def main():
    dest=H/'primary_method_commitment_v1.json';assert not dest.exists()
    donepath=TS/'hurdle_three_expert_v1/prediction_completion.json';done=read(donepath)
    assert done['status']=='COMPLETE63_THREE_EXPERT_FORECASTS_28_FITS'
    fourpath=TS/'reliability_hybrid_v1/prediction_completion.json';four=read(fourpath)
    assert four['status']=='COMPLETE77HYBRID_PREDICTIONS'
    decision=TS/'origin_energy_review_v1';audit=read(decision/'validation.json')
    for p,d in {**audit['source_pins'],**audit['output_pins']}.items():assert sha(p)==d,p
    contrasts=pd.read_csv(decision/'contrast_summary.csv')
    evidence=contrasts.loc[(contrasts.candidate=='half_hurdle_equal4')&(contrasts.reference=='equal4')]
    assert set(evidence.dataset)=={'main','external'}
    main=evidence.loc[evidence.dataset=='main'].iloc[0];external=evidence.loc[evidence.dataset=='external'].iloc[0]
    assert main.origins==main.origins_improved==3 and main.min_omission_improvement_pct>0
    assert external.origins==4 and external.mean_origin_rmsle_improvement_pct<0
    pins={str(p.resolve()):sha(p) for p in [Path(__file__),H/'confirmatory_fusion_v1.py',H/'frozen_analysis_v1.py',
        donepath,fourpath,decision/'validation.json',decision/'contrast_summary.csv',
        R/'independent_january_preparation_v1/year_forecast_ledgers_verification_v2.json',
        TS/'reliability_hybrid_v1/run.py',R/'stage3/hurdle_ensemble_v1/run.py']}
    # All-row forecast algebra replay on all seven existing development origins.
    replays=[]
    for ds,origins in {'main':['2016-06-01','2016-07-01','2016-08-01'],
        'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}.items():
        for origin in origins:
            frames={};key='original_row_id' if ds=='main' else 'row_id'
            for arm in ['equal4','hurdle','half_hurdle_equal4']:
                manifest=four if arm=='equal4' else done
                matches=[x for x in manifest['predictions'] if (x['dataset'],x['origin'],x['arm'])==(ds,origin,arm)]
                assert len(matches)==1,(ds,origin,arm)
                path=Path(matches[0]['path']);assert sha(path)==manifest['pins'][str(path)]
                f=pd.read_parquet(path);assert f[key].is_unique
                if frames:np.testing.assert_array_equal(f[key],frames['equal4'][key])
                frames[arm]=f; pins[str(path.resolve())]=sha(path)
            prediction=half_hurdle_equal4(frames['equal4'].prediction_log,frames['hurdle'].prediction_log)
            np.testing.assert_array_equal(prediction,frames['half_hurdle_equal4'].prediction_log)
            replays.append(dict(dataset=ds,origin=origin,rows=len(prediction),all_rows_exact_formula_replay=True))
            print('REPLAYED_PRIMARY_FORMULA',ds,origin,len(prediction),flush=True)
    controls=['equal4','equal3_chronos','direct_lgb127','ordinary_hurdle','half_lgb_weekly']
    models=[dict(name='half_hurdle_equal4',role='candidate')]+[dict(name=n,role='control') for n in controls]
    contrasts=[dict(dataset=ds,candidate='half_hurdle_equal4',control=c) for ds in ['bdg2017','cofactor2021'] for c in controls]
    analysis=dict(schema='frozen_cluster_analysis_v1',method='paired_cluster_percentile_bonferroni',replicates=10000,
        seed=20261010,families=[dict(name=name,scope=scope,family_alpha=.05,contrasts=contrasts) for name,scope in
            [('year_entry_confirmatory','year_entry_primary'),('seasonal_prequential_secondary','four_origin_prequential_secondary')]])
    validate(dict(models=models,statistical_analysis=analysis))
    commitment=dict(status='FROZEN_PRIMARY_METHOD_AND_COMPARISON_COMMITMENT_NOT_SOURCE_ACCESS_RELEASE',
        created_at=datetime.now().astimezone().isoformat(),candidate='half_hurdle_equal4',
        formula='.5*ordinary_hurdle + .5*equal4; equal4=(direct_LGB127+weekly_mean28d+Chronos2+TimesFM3)/4',
        weights=dict(ordinary_hurdle=.5,direct_lgb127=.125,weekly_mean28d=.125,Chronos2=.125,TimesFM3=.125),
        target_space='Dataset-specific established log1p precision and original hourly units',
        target_datasets=['bdg2017','cofactor2021'],same_primary_formula_both_datasets=True,
        historical_development_choice='Selected adaptively on already exposed ASHRAE development; all3origins improve and every origin omission preserves gain. CU-BEMS deterioration explicitly retained; no dataset-specific method switch.',
        main_development_gain_over_equal4_pct=float(main.mean_origin_rmsle_improvement_pct),
        cu_bems_development_gain_over_equal4_pct=float(external.mean_origin_rmsle_improvement_pct),
        models=models,statistical_analysis=analysis,formula_replays=replays,source_pins=pins,
        expert_recipes=dict(direct_tree='Existing LGB127 parameters,9999round cap,60patience,history-only28day selector,clean-before-global300k BDG validation sampling',
            hurdle='Existing occurrence binary-logloss and positive-log RMSE heads,matched LGB127 parameters; clip float32 within-seed products then averagefloat64; no threshold/weight tuning',
            foundation='Pinned original Chronos2/TimesFM3 inference recipes; no pending fine-tuned replacement',
            history='Existing28day weekly-phase estimator and sequence eligibility',
            seeds=dict(bdg2017=[20261009],cofactor2021=[20261009,20261010,20261011])),
        primary_weather_policy='Observed-weather-conditional; identical weather input availability within each candidate-control contrast',
        weather_sensitivity='Preserve fixed past-weather-proxy analysis separately; neither choose primary method nor blend weights from those future-year scores',
        calendar_policy='January year-entry primary; fixed April/July/October prequential secondary; all eight forecasts sealed before scoring',
        pending_model_policy='Finish existing queue as benchmark evidence. No replacement of this primary candidate using pending development comparisons or held-out scores.',
        statistical_claim='Two separate Bonferroni families of10contrasts. No joint all-family error-rate claim.',
        algorithmic_novelty_proven=False,contribution_scope='Empirical expert complementarity and zero/positive demand trade-offs; independent transfer and temporal stability to be tested',
        future_target_values_read=False,source_access_authorized=False,final_runnable_release_complete=False,
        remaining='Bind and verify complete expert preparation/training/inference/fallback workers and target-source pins in the runnable pre-fit release before any reserved energy access.')
    write(dest,commitment)
    with (H/'主稿方法收斂與固定比較.txt').open('x',encoding='utf8') as f:
        f.write('主稿主要候選固定為 half_hurdle_equal4（H4），兩個保留年度均使用同一公式。\n'
            '組合為一半 ordinary hurdle 加一半 E4；E4 是 direct LGB127、weekly mean28d、Chronos2、TimesFM3 的等權平均。\n'
            '此選擇使用已揭露的開發資料：ASHRAE 三起點均改善，省略任一起點仍改善；CU-BEMS 的平均退步保留在 Results 與 Discussion，不為它改選方法。\n'
            '既定 GPU 排程繼續作比較證據，後續結果不再替換主要候選。固定比較包括 E4、E3、直接樹模型、單獨 hurdle、樹模型與週期歷史的半半融合。\n'
            '1 月起點為主要確認，四季循序更新為次要分析；兩個資料集各5個對照構成10項比較家族，使用10000次配對 cluster bootstrap、Bonferroni 尾端校正。\n'
            '這是方法選擇的不可回頭承諾，尚不是可讀取保留能耗的完整執行 release；訓練／推論實作與來源需接齊後再啟動。\n'
            '固定平均與 hurdle 本身是既有技術，不能當成已證明的新演算法。論文贡献依據是互補性、需求條件下的收益與代價，以及待驗證的跨年與跨資料集結果。\n')
    print('PRIMARY_METHOD_COMMITMENT_SHA256',sha(dest),flush=True)

if __name__=='__main__':main()
