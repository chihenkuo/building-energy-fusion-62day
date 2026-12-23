from pathlib import Path
import json, hashlib, datetime, psutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
release=ROOT/'release_v1.json'
assert sha(release)=='ecc1dd9f0e4fbf6276ff5fef3e8da1f36ba4494861bef4a95c7c2531a21e5871'
events=[json.loads(x) for x in (ROOT/'queue_events.jsonl').read_text(encoding='utf-8').splitlines()]
event=events[0];queue=psutil.Process(event['pid']);previous=psutil.Process(event['predecessor_pid'])
assert any('budget_queue.py' in arg for arg in queue.cmdline())
assert abs(previous.create_time()-event['predecessor_created'])<.01
source=ROOT.parent/'timexl_numeric_v1'
old_events=[json.loads(x) for x in (source/'events.jsonl').read_text(encoding='utf-8').splitlines()]
completed=[x for x in old_events if x['state']=='JOB_TERMINAL' and x['status']=='COMPLETE']
r=dict(status='VERIFIED_LIVE_QUEUE_FOR_FROZEN_PAIRED800_STEP_STUDY',time=datetime.datetime.now().astimezone().isoformat(),
    release_sha256=sha(release),queue_pid=queue.pid,queue_created=queue.create_time(),session_id=99405,
    predecessor_pid=previous.pid,predecessor_created=previous.create_time(),predecessor_completed_jobs=len(completed),
    planned_jobs=48,planned_fits=96,new_project_fits_completed=0,synthetic_fits_completed=2,synthetic_steps_per_fit=225,
    queue_children=[x.pid for x in queue.children(recursive=True)],
    pre_freeze_repairs=['Renamed queue.py to budget_queue.py to avoid shadowing Python standard-library queue','Corrected backend log decoder to UTF-8'],
    original_release_unchanged=sha(source/'release_v1.json')=='6f35985459aa8db8143c56688e37add29fb1acecaa80ad74bbcafc9a09f4a72d',
    convergence_proven=False,accuracy_claim=False,full_TimeXL_reproduction=False)
with (ROOT/'launch_audit.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
text='''TimeXL 數值改作與配對 CNN：800 步訓練預算敏感度實驗

啟動依據：原始實驗前 15 個已完成工作（原型模型 8 個、配對 CNN 7 個），最佳步數全部在 200 步上限，且最後一個驗證區间仍下降。這是預測起點之前的驗證資料，未依外部評分結果選擇新預算。

新增設定：兩種模型均最多 800 步，每 25 步驗證，維持相同早停規則。架構、學習率、隨機種子、資料、固定 fallback 與評分程式不變。三個主資料集起點、四個 CU-BEMS 起點，共 48 個工作及 96 次 selector/refit 訓練。

已完成：兩種模型各 225 步合成資料訓練、1488 小時完整預測、梯度與保存重載檢查。這不代表 800 步的真實資料實驗完成，也不代表已收斂。

排程：已確認等待程序存活；原始 48 個工作與評分成功完成後才開始。原始流程失敗時停止等待，不自動重啟或覆蓋原結果。CPU 兩執行緒，不占用 GPU 融合實驗。

判讀原則：分別比較 200 與 800 步下的原型模型和配對 CNN，並報告實際選定步數與時間。若 800 步仍選到上限，仍須標示收斂未證實。這是有限數值改作，不是完整 TimeXL 重現；無文字、LLM 或原作者原型正則化階段。
'''
with (ROOT/'訓練預算敏感度實驗說明.txt').open('x',encoding='utf-8') as f:f.write(text)
print(json.dumps(r,ensure_ascii=False))
