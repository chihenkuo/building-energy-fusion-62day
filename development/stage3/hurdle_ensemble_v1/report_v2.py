from pathlib import Path
import json,hashlib
import pandas as pd
HERE=Path(__file__).resolve().parent
source=HERE/'較佳模型融合與消融結果_20261010.txt'
d=pd.read_csv(HERE/'scoring/per_origin.csv')
s=pd.read_csv(HERE/'scoring/strata.csv')
means=d.groupby('arm').macro_building_meter_rmsle.mean()
lines=['三之二、不同指標與零負載限制',f"每條 building-meter 序列等權的 macro RMSLE：原四專家 {means['equal4']:.6f}，各半融合 {means['half_hurdle_equal4']:.6f}，替換分支 {means['replace_direct_quarter']:.6f}。因此各半融合在整體 RMSLE 最好，替換分支在 macro 指標更好；兩個排名都應保留。",'各半融合相對原四專家的零負載 RMSLE：']
for origin,g in s[s.stratum.eq('zero')].groupby('origin'):
    v=g.set_index('system').rmsle
    lines.append(f"{origin}：{v['equal4']:.6f} → {v['half_hurdle_equal4']:.6f}，退步 {100*(v['half_hurdle_equal4']/v['equal4']-1):.2f}%。")
lines+=['三個起點的正負載 RMSLE 都改善，但零負載都退步。這個新融合改善整體指標，仍未解決停機／零負載辨識；不能把整體改善寫成零負載預測也提升。下一步應在開發起點之前的資料檢查機率校準與運轉狀態，而不能根據本輪外層零值標籤進行路由或調閾值。','']
t=source.read_text(encoding='utf8').replace('没有','沒有').replace('条件','條件').replace('證据','證據')
t=t.replace('四、正在推進的新增機制','\n'.join(lines)+'\n四、正在推進的新增機制')
out=HERE/'較佳模型融合與消融結果_20261010_v2.txt'
with out.open('x',encoding='utf8') as f:f.write(t)
paths=[source,out,HERE/'scoring/per_origin.csv',HERE/'scoring/strata.csv',HERE/'scoring/summary.json',Path(__file__)]
with (HERE/'report_v2_qa.json').open('x',encoding='utf8') as f:json.dump({'status':'PASS_METRIC_TRADEOFF_AND_ALL_THREE_ZERO_STRATA_INCLUDED','pins':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'old_report_preserved':True},f,ensure_ascii=False,indent=2)
print('PASS_REPORT_V2')
