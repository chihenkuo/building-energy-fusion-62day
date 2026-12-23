from pathlib import Path
import json,hashlib,zipfile
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
f=pd.read_csv(ROOT/'equal_origin_summary.csv').set_index(['dataset','comparison'])
s=pd.read_csv(ROOT/'main_stratum_summary.csv').set_index(['stratum','comparison'])
h=f.loc['main','hurdle_half'];l=f.loc['main','lstm_half'];c=f.loc['external','hurdle_half']
zero=s.loc['zero','hurdle_half'].net_mse_change_pct_base_mse
positive=s.loc['positive','hurdle_half'].net_mse_change_pct_base_mse
assert zero>0 and positive<0 and c.net_mse_change_pct_base_mse<0 and c.rmsle_gain_pct<0
text=f'''Manuscript-ready results and discussion draft: complementarity diagnostics

Methods
Let A denote the four-expert mean, B an additional expert, and M=(1-w)A+wB. Predictions and residuals are expressed in log1p energy space. For each forecast origin, the exact identity
MSE(M)-MSE(A)=w[MSE(B)-MSE(A)]-w(1-w)E[(A-B)^2]
separates the weighted change in expert error from the disagreement term. This is an algebraic description of fixed predictions, not a causal decomposition or a new algorithm. We report both terms relative to the equal-origin mean baseline MSE. The primary performance metric remains the equal-origin mean RMSLE. Uncentered error cosine is E[e_A e_B]/sqrt(E[e_A^2]E[e_B^2]); it is not Pearson correlation. All analyses use saved development scores and forecasts, without fitting weights or opening reserved final-test targets.

Results
For ASHRAE, the 50% hurdle mixture incurred a weighted expert-error increase of {h.expert_error_change_pct_base_mse:.2f}% of baseline mean MSE, offset by a disagreement term of {h.disagreement_reduction_pct_base_mse:.2f}%. The resulting mean MSE reduction was {-h.net_mse_change_pct_base_mse:.2f}%, corresponding to a {h.rmsle_gain_pct:.2f}% improvement in the prespecified mean RMSLE metric. In contrast, the 50% LSTM mixture incurred a {l.expert_error_change_pct_base_mse:.2f}% expert-error increase, exceeding its {l.disagreement_reduction_pct_base_mse:.2f}% disagreement term and increasing mean MSE by {l.net_mse_change_pct_base_mse:.2f}%. The LSTM residuals had a lower mean uncentered cosine with the baseline than hurdle residuals ({l.uncentered_error_cosine:.3f} versus {h.uncentered_error_cosine:.3f}), illustrating that residual diversity alone was insufficient to justify the larger LSTM weight.

Demand-regime diagnostics
The hurdle mixture reduced mean MSE in positive-demand observations by {-positive:.2f}% but increased it in zero-demand observations by {zero:.2f}%. The sign of each effect was consistent across the three ASHRAE origins. Consequently, the aggregate gain cannot be presented as evidence that the mixture improved zero-demand prediction. The finding motivates testing conditional weighting or calibrated occurrence information, but does not establish their effectiveness. The regime labels are observed outcomes used only for retrospective analysis and cannot be supplied to a forecasting gate.

Aggregation sensitivity
For CU-BEMS, the hurdle mixture reduced equal-origin mean MSE by {-c.net_mse_change_pct_base_mse:.2f}% while worsening equal-origin mean RMSLE by {-c.rmsle_gain_pct:.2f}%. This reversal follows from averaging before versus after the square root across heterogeneous origins. It does not overturn the primary-metric conclusion: the hurdle mixture did not improve the prespecified CU-BEMS mean RMSLE. We retain the original metric and report the MSE identity only as a complementary diagnostic.

Limitations and contribution boundary
These diagnostics concern adaptively reused development origins and fixed models. Their decomposition has no bootstrap confidence intervals; origin marks represent observations rather than uncertainty bounds. CU-BEMS includes multiple metering streams from one physical building. The experiments do not establish between-building generalization, calibrated uncertainty or a novel architecture. Future-condition experts and history-only models also have different information sets. The analysis supports a concrete design question—when a supplementary expert's disagreement offsets its own error—while a publishable methodological claim still requires a tested mechanism, appropriate ablations and independent validation.

Figure 1 caption
Squared-error decomposition of fixed expert mixtures. Orange bars show the weighted change in single-expert MSE, blue hatched bars show the negative disagreement term, and black diamonds indicate their sum. Values are normalized by the equal-origin mean MSE of the four-expert baseline. Negative net values indicate lower mean MSE. Panel (a) contains three ASHRAE development origins and panel (b) four CU-BEMS origins. The primary metric is equal-origin mean RMSLE; its direction differs from mean MSE in the CU-BEMS hurdle comparison. No uncertainty intervals are shown.

Figure 2 caption
ASHRAE error changes stratified by observed zero and positive demand. Open symbols represent June, July and August 2016 forecast origins. Black diamonds normalize the equal-origin mean MSE change by the corresponding mean baseline MSE. Both panels use the same horizontal scale. The plotted origin variation is not a confidence interval. Demand strata use observed targets only for retrospective evaluation.
'''
(ROOT/'Results_Discussion_and_Figure_Captions.txt').write_text(text,encoding='utf8')
findings=f'''本輪分析的研究含意

1. ASHRAE hurdle＋四模型的效果可具體解釋為：單專家誤差項 +{h.expert_error_change_pct_base_mse:.2f}%、分歧扣減項 -{h.disagreement_reduction_pct_base_mse:.2f}%，合計平均 MSE -{-h.net_mse_change_pct_base_mse:.2f}%。這是既有預測的代數分析，不是新演算法。
2. LSTM 雖然誤差方向的相似度較低，但較高的個別誤差抵銷了互補收益；不能只依「模型不同」選擇融合專家。
3. hurdle 融合在正耗能觀測的平均 MSE 改善 {-positive:.2f}%，零耗能觀測卻惡化 {zero:.2f}%。論文不可宣稱目前收益來自更好的零耗能處理。
4. CU-BEMS 的平均 MSE 略好而主要 RMSLE 略差，已明確保留並揭露，不能改換主指標宣稱外部驗證成功。
5. 後續待驗證的是依可用歷史特徵、預測距離及 occurrence 預測調整權重；不能把未來真實的零／正耗能分類當成模型輸入。

交付：兩張300dpi PNG、可編輯SVG、向量PDF、逐起點／分層CSV、可重跑分析與繪圖程式，以及英文結果／討論／圖說草稿。
'''
(ROOT/'研究含意與寫作界線_20261010.txt').write_text(findings,encoding='utf8')
manifest=json.loads((ROOT/'figure_manifest.json').read_text())
for path,digest in {**manifest['source_pins'],**manifest['output_pins']}.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
qa=dict(status='PASS_TWO_FIGURES_NUMERIC_SOURCE_CHECKS_AND_RENDERED_VISUAL_REVIEW',
    checked_pngs=['fusion_error_decomposition.png','demand_regime_diagnostics.png'],
    checks=['Both rendered PNGs visually reviewed; final regime figure rechecked after matching horizontal scales.',
      'Titles, axis labels, all origin marks, footnotes and legends visible without clipping.',
      'Signs, six net labels and regime results reconciled with checked CSVs.',
      'Color is supplemented by hatching, marker shapes and direct labels.',
      'No invented uncertainty; origin marks explicitly distinguished from confidence intervals.',
      'MSE versus primary RMSLE ranking reversal explicitly disclosed.'],
    pdf_svg_note='Vector exports share the inspected Matplotlib figure; no separate PDF-render or SVG-editor inspection claimed.',
    figure_manifest_sha256=hashlib.sha256((ROOT/'figure_manifest.json').read_bytes()).hexdigest())
(ROOT/'figure_qa.json').write_text(json.dumps(qa,indent=2),encoding='utf8')
package=ROOT/'complementarity_figures_and_analysis_20261010.zip'
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in ['.py','.txt','.csv','.json','.png','.pdf','.svg']:z.write(path,path.name)
with zipfile.ZipFile(package) as z:assert z.testzip() is None;count=len(z.namelist())
print('PACKAGED',count,'files',package.stat().st_size,'bytes')
print(findings)
