"""Immutable live-process snapshot and reader-facing adaptation protocol."""
from pathlib import Path
import sys,datetime,psutil
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS))
from panel import *
old=TS/'requested_six_papers_status_20261010_timexl_source.json';state=read(old)
stamp=datetime.datetime.now().astimezone().isoformat();controller=psutil.Process(16600)
need(abs(controller.create_time()-1791580513.8065944)<.01,'Reused CPU controller PID')
for paper in state['papers']:
    if paper['method']!='TimeXL':
        p=psutil.Process(paper['live_controller_pid']);need(abs(p.create_time()-paper['controller_created'])<.01,'Reused queued PID')
        paper.update(process_live_now=True,active_children_now=[x.pid for x in p.children(recursive=True)])
    else:
        paper.update(status='NUMERICAL_REGRESSION_ADAPTATION_RUNNING_FULL_MULTIMODAL_METHOD_INCOMPLETE',
            finding='Official convolution reused; Appendix-G-inspired numerical prototype reconstruction and matched CNN control implemented. Both pass synthetic full1488h training, nonzero gradient and checkpoint reload checks.',
            next_requirement='Finish48 numeric jobs and compare with matched control; actual text modality, prototype evidence/regularizers and prediction/reflection/refinement LLM stages remain absent.',
            numeric_release=str(ROOT/'release_v1.json'),numeric_release_sha256=sha(ROOT/'release_v1.json'),
            backend_checks=str(ROOT/'backend_checks.json'),backend_checks_sha256=sha(ROOT/'backend_checks.json'),
            live_controller_pid=controller.pid,controller_created=controller.create_time(),
            process_live_now=True,active_children_now=[x.pid for x in controller.children(recursive=True)],
            full_TimeXL_reproduction=False,project_accuracy_available=False)
state.update(status='FIVE_METHODS_QUEUED_TIMEXL_NUMERIC_ADAPTATION_RUNNING',time=stamp,
    source_snapshot_sha256=sha(old),previous_goal_turn_classification='Progress: completed28 fixed hurdle-LSTM comparison scores and numerical verification.',
    current_turn_progress=['Implemented numerical prototype regression adaptation and matched CNN control.',
      'Passed full-horizon synthetic implementation checks; froze48-job96-fit protocol.',
      'Started first actual ASHRAE training job on CPU; GPU foundation priority continues.'])
write(TS/'requested_six_papers_status_20261010_timexl_numeric.json',state)
curve=ROOT/'runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0/selection_curve.jsonl'
progress=[__import__('json').loads(x) for x in curve.read_text(encoding='utf8').splitlines()] if curve.exists() else []
write(ROOT/'launch_snapshot.json',dict(time=stamp,controller_pid=controller.pid,controller_created=controller.create_time(),
    children=[dict(pid=x.pid,created=x.create_time(),status=x.status()) for x in controller.children(recursive=True)],
    first_job_training_curve=progress,release_sha256=sha(ROOT/'release_v1.json'),accuracy_available=False))
text='''TimeXL 數值回歸改作與對照實驗

目前工作：已實作並啟動真實 ASHRAE 訓練。尚未完成資料集評分。

來源：TimeXL, NeurIPS 2025；官方補充程式與論文附錄 G。
https://arxiv.org/html/2503.01013v3#A7

實作範圍
1. 使用官方時間序列卷積運算：tanh、4/8 小時視窗、32 維特徵。
2. TimeXLNumAdapt：每種視窗20個可學習原型；以正規化 Gaussian 相似度重建片段特徵。
3. MatchedConvReg：相同卷積、時間池化與回歸層，省略原型重建；其餘訓練設定相同。
4. 兩組皆池化為24個時間區塊，接 softplus 參數化的非負權重線性層，直接輸出1488小時。
5. 輸入672小時歷史耗能及10項歷史日曆／天氣特徵；不讀預測期間耗能，不使用未來天氣特徵。

必須揭露的改作
附錄沒有足夠程式細節可驗證完全等價。相似度正規化、24區塊池化、非負權重參數化皆為本專案的具體選擇。
本階段只有數值分支，以 masked MSE 訓練，沒有分類損失、原型正則化、原型投影、文字輸入或 LLM。
因此本實驗只能稱為 TimeXL 啟發的數值回歸改作，不能填入完整 TimeXL 重現的結果欄。
原型尚未被投影到真實訓練片段，不能宣稱已具備忠實的案例解釋。

預先固定的實驗
兩模型 × 主資料集3起點4表種／CU-BEMS4起點3表種，共48工作。
每工作先以預測起點之前的62天驗證區間選擇步數，再重訓，最多200選擇步、單一固定種子；共96次計畫擬合。
所有48工作完成後才解碼既有開發評分區間。保留最終測試不使用。
歷史不足的序列延用既有 LightGBM 回退；CU-BEMS仍是單一實體建築，不能當成多建築泛化證據。
CPU兩執行緒順序執行，既有GPU實驗維持運作。每工作資源上限7200秒，若失敗保留檔案供檢查。

已驗證
兩模型均通過合成資料完整1488小時訓練、所有參數梯度、官方卷積逐值吻合、未來協變量擾動不變性與存檔重載預測吻合。
這些檢查只驗證實作，尚無預測精度或原型有效性的結論。
'''
(ROOT/'TimeXL數值改作實驗說明_20261010.txt').write_text(text,encoding='utf8')
print('RECORDED',stamp,'curve_rows',len(progress),flush=True)
