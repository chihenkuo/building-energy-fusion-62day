from pathlib import Path
import json,hashlib,csv
ROOT=Path(__file__).resolve().parent;OTHER=ROOT.parent/'timexl_representation_floor_audit_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
native=read(ROOT/'summary.json');floor=read(OTHER/'summary.json')
assert native['series_ids']==floor['series_ids'] and native['sample_streams']==floor['sample_streams']==64
assert native['origin']==floor['origin'] and native['meter']==floor['meter']==0
for packet in [native,floor]:
    assert packet['status']=='PASS64_STREAMS_TWO_FROZEN_CHECKPOINT_REPLAYS_AND_COMPONENT_DIAGNOSTICS'
    for p,h in packet['source_pins'].items():assert sha(Path(p))==h,p
    assert max(packet['maximum_replay_difference'].values())<=1e-5
rows=[]
for condition,packet in [('native',native),('floor01',floor)]:
    for family,values in packet['median_component_diagnostics'].items():rows.append(dict(condition=condition,family=family,**values))
with (ROOT/'paired_condition_components.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['已訓練數值模型：歷史特徵項與偏置項診斷','',
    '固定抽樣64條序列，主資料2016-07-01起點、電表類型0。各模型重播95232個已保存預測值，最大差異小於1e-5；只使用預測起點之前歷史，不讀取未來答案。',
    '模型在標準化座標下輸出：歷史特徵的線性投影＋共用的預測時間偏置，再以各序列歷史均值及尺度還原。','',
    '歷史特徵項RMS／偏置項RMS的序列中位數：']
for r in rows:lines.append(f"{r['condition']} / {r['family']}: {100*r['component_to_bias_rms_ratio']:.3f}%")
lines+=['','原型注意力的平均熵有效數量（每個卷積核20個原型）：']
for kernel in ['4','8']:
    a=native['mean_attention_by_kernel'][kernel];b=floor['mean_attention_by_kernel'][kernel]
    lines.append(f"kernel{kernel}: 原生 {a['entropy_effective_count']:.3f}；尺度下限 {b['entropy_effective_count']:.3f}。")
lines+=['','判讀：',
    '原型路徑有非零輸出，且其注意力並非完全均勻。但在這個樣本和200步設定下，兩模型的歷史特徵項均小於共用偏置；CNN的比值尤其小。',
    '尺度下限提高了歷史特徵項幅度，也提高偏置幅度；相對比值只小幅上升，不能據此判定已解決訓練不足。',
    '上述百分比不是預測值占比、解釋變異比例或誤差貢獻。歷史均值與尺度本身也攜帶歷史訊息，所以不能說模型完全忽略歷史。',
    '注意力更集中不等同於原型有物理意義，也不證明預測較佳。尚未用真正的移除／重訓消融估計原型的預測效益。',
    '下一個判斷依據是已排程的800步結果和完整前處理配對比較；若相同弱歷史特徵現象持續，才進一步檢驗輸出頭參數化或初始化。這是待驗證假說，非已證實原因。']
report=ROOT/'模型內部訊號與前處理配對診斷.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
result=dict(status='PASS_IDENTICAL64_STREAM_SAMPLE_FOUR_CHECKPOINT_DIAGNOSTICS',
    source_pins={str(p):sha(p) for p in [ROOT/'summary.json',OTHER/'summary.json',Path(__file__)]},
    report_sha256=sha(report),new_fits=0,targets_read=False,forecast_accuracy_claim=False,causal_contribution_claim=False)
(ROOT/'condition_comparison_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n'.join(lines))
