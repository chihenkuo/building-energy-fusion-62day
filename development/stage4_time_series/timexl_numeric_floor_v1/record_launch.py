from pathlib import Path
import json,hashlib,datetime,psutil
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
release=ROOT/'release_v1.json';assert sha(release)=='bb58a66ae843e879880ef977b077227c092e4828097da1024b940d2f3228d72e'
events=[json.loads(x) for x in (ROOT/'events.jsonl').read_text(encoding='utf-8').splitlines()]
process=psutil.Process(events[0]['pid']);assert any('timexl_numeric_floor_v1' in x for x in process.cmdline())
children=process.children(recursive=True);assert children
audit=read(ROOT.parent/'timexl_scaling_audit_v1/summary.json');multi=read(ROOT.parent/'timexl_scaling_audit_v1/multichannel_replay.json')
result=dict(status='VERIFIED_LIVE_PAIRED_TARGET_FLOOR_EXPERIMENT',time=datetime.datetime.now().astimezone().isoformat(),
    controller_pid=process.pid,controller_created=process.create_time(),session_id=14733,
    children=[dict(pid=p.pid,created=p.create_time()) for p in children],release_sha256=sha(release),planned_jobs=48,planned_fits=96,
    dataset_accuracy_not_yet_available=True,target_scale_floor=.1,selector_budget_steps=200,
    trigger_source_pins={str(p):sha(p) for p in [ROOT.parent/'timexl_scaling_audit_v1/summary.json',ROOT.parent/'timexl_scaling_audit_v1/multichannel_replay.json']},
    scalar_candidate_windows=audit['statistics']['candidate_windows'],multichannel_tiny_scale_confirmations=multi['tiny_scale_windows'],
    objective_changes='Changes scale and relative weighting of normalized training MSE; not merely precision.',
    pre_freeze_check_repair='Aligned expected covariate statistics with BaseModel set-derived normalization column order.',
    original_experiments_unchanged=True,full_TimeXL_reproduction=False,final_test_read=False,novelty_claim=False)
with (ROOT/'launch_audit.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
text='''數值原型模型與配對CNN：目標尺度下限消融

已啟動真實資料實驗：兩種架構使用相同目標尺度下限0.1，200步上限及原有歷史驗證選步規則。主資料3起點、CU-BEMS4起點，共48工作、96次selector/refit訓練；全部預測完成後才評分。

啟動依據：單一歷史訓練區段1283條序列、115702個可用候選窗的診斷，发现410個極小尺度視窗，其中408個觀測輸入完全相同。最大的30個窗以實際多變數BaseModel標準化重播，全部確認尺度小於1e-4。

驗證：兩種架構均通過完整1488小時預測、合成訓練與checkpoint重載。尺度下限從建構子恢復，不需推論時手動補設定；只改目標縮放，氣象尺度、可用性遮罩與原本缺值處理不變。未來目標擾動不影響標準化統計。

公平比較：原型與CNN使用同樣設定，與各自既有原生200步版本比較。0.1沿用本專案先前的conditioning對照，未依本次外部評分搜尋。這項操作也會改變標準化MSE對不同視窗的相對加權，不是純粹浮點精度修正。

目前尚無這組前處理的完整預測成效。歷史均值診斷中的巨大正規化誤差下降不能當成RMSLE改善，也不能視為新方法貢獻。原始200步與800步方案均保留。
'''.replace('发现','發現')
with (ROOT/'尺度下限消融實驗說明.txt').open('x',encoding='utf-8') as f:f.write(text)
print(json.dumps(result,ensure_ascii=False))
