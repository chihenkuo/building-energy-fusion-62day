from pathlib import Path
import json,csv,hashlib,math,statistics
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(H/'results.json')
for f,h in r['source_pins'].items():assert sha(Path(f))==h
def csvread(name):
    with (H/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
wide=csvread('origin_rmsle.csv');omission=csvread('origin_omission_sensitivity.csv')
assert len(wide)==7 and len(omission)==35
for c in r['primary_contrasts']:
    x=[row for row in wide if row['dataset']==c['dataset']]
    ref=sum(float(row[c['reference']]) for row in x)/len(x)
    cand=sum(float(row[c['candidate']]) for row in x)/len(x)
    assert math.isclose(100*(ref-cand)/ref,c['mean_origin_rmsle_improvement_pct'],abs_tol=1e-12)
    assert sum(float(row[c['candidate']])<float(row[c['reference']]) for row in x)==c['origins_improved']
    for y in [i for i in omission if i['dataset']==c['dataset'] and i['candidate']==c['candidate'] and i['reference']==c['reference']]:
        z=[row for row in x if row['origin']!=y['omitted_origin']]
        rr=statistics.mean(float(row[c['reference']]) for row in z);cc=statistics.mean(float(row[c['candidate']]) for row in z)
        assert math.isclose(100*(rr-cc)/rr,float(y['relative_improvement_pct']),abs_tol=1e-12)
assert next(float(x['relative_improvement_pct']) for x in omission if (x['dataset'],x['candidate'],x['reference'],x['omitted_origin'])==('main','conditional3','generic3','2016-06-01'))<0
text='''逐起點穩定性與能源應用指標核對
2026年10月10日

本次僅重新整理已保存的開發評分摘要；沒有新訓練、沒有讀取任何原始或保留目標，也沒有重新挑選融合權重。分析六個既有模型、七個起點，共42個起點分數、24個CU-BEMS每日指標摘要。所有比較使用相同觀測列數與相同完整日覆蓋。這不是新的獨立測試。

一、平均改善是否依賴單一起點
ASHRAE中，half hurdle + half equal4相對equal4三個起點全部改善，改善幅度1.325%至2.942%；省略任一起點後仍改善1.890%至2.672%。這支持「在三個既有開發起點上方向一致」，不能擴張為跨年份或跨資料集穩健。

相反地，條件三專家相對通用三專家的平均改善0.414%，主要來自六月：六月改善1.243%，七月僅微幅改善，八月變差。省略六月後，剩下兩個起點的平均RMSLE反而惡化0.036%。因此初稿中的小幅正向對比必須增加此敏感性說明，不能單靠site-bootstrap區間宣稱穩健的時間泛化。

加入LSTM成equal5的ASHRAE平均改善0.403%，三個起點只有一個改善；省略不同起點後，方向可能反轉。這進一步支持不把LSTM提升為主方法必要組件。

CU-BEMS中，hurdle融合相對equal3只有一個起點改善；省略任一起點後仍然較差。条件三專家相對通用三專家也只有一個起點的RMSLE改善。

二、RMSLE與實際能源用途並不給出相同選擇
以下數值是四個起點摘要的等權平均；能源MAE單位kWh，單一分表每日尖峰MAE單位kW。
模型                         每日能耗MAE    每日尖峰MAE
equal3 Chronos                15.7614        1.8691
equal4                        15.2794        1.8623
half hurdle + half equal4      16.3680        1.9629
equal5 LSTM                   16.6540        2.0958
通用三專家                     16.3957        1.9145
條件三專家                     15.9888        1.8521

增加TimesFM3使CU-BEMS主要RMSLE惡化0.933%，卻使每日能耗MAE改善3.058%，而且四個起點的能耗MAE都改善。因此「額外基礎模型的價值依用途而定」比「外部資料完全沒有收益」更精確。主要指標仍然維持RMSLE，不改用有利的次要指標宣布勝出。

條件三專家相對通用三專家的CU-BEMS主要RMSLE沒有改善，但每日能耗MAE改善2.482%，分表每日尖峰MAE改善3.262%，兩項各有三個起點改善。這屬於描述性用途取捨；未新估信賴區間，也不是已證明整體優勢。

hurdle融合相對equal4的每日能耗MAE惡化7.124%，每日尖峰MAE惡化5.402%，兩項各只有一個起點改善。此結果需要保留在主方法的外部失效分析。

三、覆蓋與解釋限制
完整日是每個分表有24個不同小時的日；不是整棟建築同時尖峰。四個起點可用的完整分表日分別為5376、5503、6429、6118，占有觀測分表日的77.42%、76.69%、86.41%、90.61%。缺測日排除會影響代表性，不能將其補零。平均偏差是四個起點偏差百分比的平均，不能說成合併全部能源量的總偏差。

省略起點分析不重新訓練，亦非leave-one-out交叉驗證。ASHRAE各起點的預測窗重疊，CU-BEMS只有一棟實體建築。這些分析補足現有初稿的論證，不提供SOTA、獨立測試或節能效益證明。
'''
(H/'逐起點穩定性與能源用途分析.txt').write_text(text,encoding='utf8')
english='''Origin sensitivity. The ASHRAE hurdle blend improved RMSLE at all three development origins, with origin-wise gains of 1.325–2.942% over E4. Omitting any one origin preserved an improvement of 1.890–2.672%. By contrast, the 0.414% mean benefit of the conditioned three-expert gate over the generic gate was concentrated in June. Omitting June changed the mean contrast to a 0.036% deterioration. The equal-five LSTM mixture improved only one of the three ASHRAE origins. These are descriptive omission analyses without refitting, not independent cross-validation.

Energy application outcomes. Across four CU-BEMS origins, E4 reduced mean daily energy MAE from 15.761 to 15.279 kWh relative to E3, a 3.058% improvement, despite a 0.933% deterioration in the primary RMSLE. Daily energy MAE improved at all four origins. The conditioned three-expert gate also reduced daily energy MAE from 16.396 to 15.989 kWh and submeter daily-peak MAE from 1.915 to 1.852 kW relative to the generic gate, improvements of 2.482% and 3.262%, while the primary RMSLE did not improve. Conversely, the hurdle blend increased both daily energy MAE and peak MAE relative to E4, by 7.124% and 5.402%. These secondary outcomes quantify application-dependent trade-offs and do not replace the prespecified primary metric.

Coverage. Daily outcomes are evaluated only on complete 24-hour submeter days, with 5,376, 5,503, 6,429 and 6,118 such days at the four origins. This retains 76.69–90.61% of observed stream-days and may limit representativeness. Summary values equally weight origin-specific means; mean bias percentages are not pooled energy biases. Submeter peaks are not coincident whole-building peaks. No new uncertainty interval or measured energy-saving claim is attached to these descriptive results.
'''
(H/'Results_Discussion_insertion.txt').write_text(english,encoding='utf8')
outputs=list(H.glob('*.csv'))+[H/'results.json',H/'逐起點穩定性與能源用途分析.txt',H/'Results_Discussion_insertion.txt']
v=dict(status='PASS42_ORIGIN_SCORES_24_DAILY_SUMMARIES_35_OMISSION_IDENTITIES',source_pins=r['source_pins'],output_pins={str(x):sha(x) for x in outputs},source_summary_reaggregation_only=True,raw_target_replay=False,new_fits=0,new_target_reads=False,final_test=False,primary_metric_unchanged=True)
(H/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
print(v['status'])
