"""Interpret already validated aggregate results; no target reads or new fits."""
from protocol import *
import numpy as np
import pandas as pd


def main():
    d = H / 'results'
    validation = read(d / 'validation.json')
    need(validation['status'] == 'PASS_ALL_ROWS_AND_NESTED8192_SCORE_RECONCILIATION', 'Validate first')
    summary = read(d / 'summary.json')
    need(sha(d / 'summary.json') == validation['summary_sha256'], 'Changed summary')
    verify(summary['pins'])
    need(sha(d / 'equal_meter_sensitivity.csv') == validation['balanced_meter_sha256'], 'Changed sensitivity')
    overall = pd.read_csv(d / 'overall.csv').set_index('arm')
    pool = pd.read_csv(d / 'pooled_strata.csv').set_index(['arm', 'stratum'])
    per = pd.read_csv(d / 'per_meter_strata.csv')
    balanced = pd.read_csv(d / 'equal_meter_sensitivity.csv').set_index('arm')
    comparisons = []
    for arm in ARMS:
        for stratum in pool.loc[arm].index:
            a, b = pool.loc[(arm, stratum)], pool.loc[('lgb_all', stratum)]
            need(a.n == b.n, 'Unmatched comparison')
            comparisons.append(dict(arm=arm, stratum=stratum, n=int(a.n),
                rmsle=a.rmsle, reference_rmsle=b.rmsle,
                gain_pct=100 * (1 - a.rmsle / b.rmsle) if b.rmsle > 0 else None,
                reduction_sse=b.sse - a.sse))
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(d / 'matched_stratum_gains.csv', index=False)
    half = overall.loc['half_lgb_tabm']
    lines = ['LightGBM＋TabM：完整區間結果與下一步判斷', '',
        f"固定模型、固定各半融合；{summary['rows']:,}筆觀測，2016-06-03至2016-08-03。",
        '本次新增推論與評估，沒有新訓練；每個meter的原始訓練樣本仍為65,536筆。', '',
        '一、匹配全量比較（RMSLE越低越好）']
    for arm in ARMS:
        r = overall.loc[arm]
        lines.append(f"{arm}: {r.rmsle:.6f}；相對LightGBM改善{r.point_gain_pct:.3f}%；site bootstrap 95%區間[{r.lower95_pct:.3f}, {r.upper95_pct:.3f}]%。")
    lines += ['', '二、融合的分層結果（均對相同列的LightGBM）']
    h = comparison[comparison.arm == 'half_lgb_tabm'].set_index('stratum')
    for label in ['zero', 'positive', 'sample_excluded', 'first_7_days', 'days_8_28', 'days_29_62', 'clean_evaluation', 'seen_stream', 'unseen_stream']:
        r = h.loc[label]
        lines.append(f"{label}: n={int(r.n):,}；RMSLE={r.rmsle:.6f}；改善={r.gain_pct:.3f}%。" if r.n else f'{label}: n=0，無法評估。')
    need(np.isclose(h.loc[['zero', 'positive'], 'reduction_sse'].sum(), h.loc['all', 'reduction_sse'], rtol=1e-10, atol=1e-6), 'SSE partition mismatch')
    for label in ['zero', 'positive']:
        lines.append(f"{label}對總平方誤差降低量的貢獻：{h.loc[label, 'reduction_sse']:.3f}（負值表示惡化）。")
    lines += ['', '三、meter異質性與取樣組成']
    wins = 0
    for meter in sorted(per.meter.unique()):
        q = per[(per.meter == meter) & (per.stratum == 'all')].set_index('arm')
        gain = 100 * (1 - q.loc['half_lgb_tabm', 'rmsle'] / q.loc['lgb_all', 'rmsle'])
        wins += gain > 0
        lines.append(f"meter {meter}: n={int(q.loc['lgb_all', 'n']):,}；LightGBM={q.loc['lgb_all', 'rmsle']:.6f}；TabM={q.loc['tabm_cpu', 'rmsle']:.6f}；各半融合={q.loc['half_lgb_tabm', 'rmsle']:.6f}；改善{gain:.3f}%。")
    b = balanced.loc['half_lgb_tabm']
    lines += [f"四種meter等權MSE再取平方根：融合={b.equal_meter_root_mean_mse:.6f}；改善{b.gain_pct_vs_lgb:.3f}%。",
        '原8192筆各meter等量，全量資料的meter比例不同；不能用兩次pooled RMSLE差異直接判斷泛化變好或變差。', '', '四、判斷']
    if half.point_gain_pct > 0:
        lines.append(f'固定融合在本次全量比較有改善，{wins}/4種meter改善。')
    else:
        lines.append(f'固定各半融合未改善本次全量主指標；{wins}/4種meter改善，先前抽樣改善不足以支持整體優勢。')
    lines.append('探索性區間完全在正值，支持此既有開發設定中的改善。' if half.lower95_pct > 0 else '探索性區間沒有完全落在正值，尚不能據此宣稱穩定優勢。')
    lines += ['這項實驗檢查固定融合的延伸表現；它不是條件式融合已成功的證據，也不是方法創新性的證明。',
        '條件式融合仍需用預測起點以前的歷史區間學習權重，再完成多起點、外部資料集與去除各模組的消融比較。',
        '不因本結果改動正在執行的凍結實驗；如新增候選，需另行固定設定並標示為開發分析。', '', '五、範圍與限制',
        '開發資料已反覆使用；排除舊抽樣列後也不是全新最終測試。site bootstrap僅條件於已訓練模型，未校正多重比較。',
        '這裡使用觀測未來天氣，且起點不同於June1主實驗，不能混排或聲稱部署預報性能。',
        '沒有外部資料集新結果、沒有全量重新訓練、沒有新增最終測試讀取。']
    output = d / 'TabM融合完整區間判讀_20261010.txt'
    output.write_text('\n'.join(lines) + '\n', encoding='utf8')
    write(d / 'interpretation_validation.json', dict(status='PASS_MATCHED_STRATA_AND_ZERO_POSITIVE_SSE_RECONCILIATION',
        source_validation_sha256=sha(d / 'validation.json'), script_sha256=sha(Path(__file__)),
        output_pins={str(p): sha(p) for p in [output, d / 'matched_stratum_gains.csv']}, new_fits=0, target_reads=False))
    print(output)


if __name__ == '__main__':
    main()
