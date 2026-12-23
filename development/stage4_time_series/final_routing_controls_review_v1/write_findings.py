from pathlib import Path
import json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent
v=json.loads((H/'verification.json').read_text(encoding='utf8'))
assert v['status']=='PASS126_PREDICTION_HASHES_63_FITS_SCORE_ARITHMETIC_AND_CONTRAST_POINTS'
n=pd.read_csv(H/'neural_gate_v1_contrasts.csv');f=pd.read_csv(H/'matched_four_expert_v1_contrasts.csv')
def one(frame,ds,candidate,reference):
    x=frame[(frame.dataset==ds)&(frame.candidate==candidate)&(frame.reference==reference)]
    assert len(x)==1
    r=x.iloc[0]
    return f"{r.gain_percent:+.3f}%（探索性95%區間 {r.exploratory_ci_low:+.3f} 至 {r.exploratory_ci_high:+.3f}%）"
body='''新完成路由控制的核對與收斂判斷

驗證範圍
126組預測檔雜湊、63次新模型的設定／特徵選擇／歷史校準時間界線、126個分期分數、54份ASHRAE分組誤差、94個零／非零誤差分割，以及74個配對比較點估計均核對通過。
已核對56個既有核心控制的分數重現。神經控制的另外7個half-hurdle控制由原評分器重播，這次獨立核對其預測雜湊與分組加總，未另向原始half-hurdle彙總檔核對。信賴區間本次未重新抽樣；未重新逐列解碼目標／預測來計算誤差。沒有讀取最終保留期目標。

神經網路路由
四個固定80epoch的MLP控制沒有超過目前各資料集的最強簡單融合。這是單一種子與固定計算預算的比較，不代表所有神經路由都不適用。
相同三專家MLP下，加入可靠度特徵相對generic MSE路由：
ASHRAE：{ng_main}
CU-BEMS：{ng_ext}
將MSE改為歷史校準最佳專家的交叉熵分類目標，相對generic MSE：
ASHRAE：{ce_main}
CU-BEMS：{ce_ext}
交叉熵的ASHRAE平均RMSLE為0.984324，仍未超過E4的0.982876或half-hurdle的0.961003；不能將相對較弱控制的改善當作最佳方法的突破。

四專家matched control
固定相同專家池、歷史樣本與fallback後，conditioned4相對generic4：
ASHRAE：{four_main}
CU-BEMS：{four_ext}
因此目前沒有證據把可靠度描述子宣稱為跨資料集穩定改善的核心創新。各特徵移除的完整結果保留在matched_four_expert_v1_contrasts.csv，不以最好的一項替代原先完整路由。

寫作處理
Results客觀呈現控制與消融數據；Discussion說明特徵資訊、路由容量與訓練目標各自的作用，以及相對架構控制改善不等於超過強基線。不要展開新的模型或超參數搜尋。本次核對尚未寫入v9，應與新完成的COFACTOR四專家transfer核對後一起整合。

後续工作
COFACTOR matched transfer的120組分數已由原控制器完成，但本次尚未獨立核對。獨立保留期評估仍未開始。Chronos2修訂worker已新增兩個eval呼叫，原訓練超參數與重載rtol/atol未變，tiny CPU實際worker流程通過；尚未用修訂worker完成實際GPU全序列預測。
'''.format(ng_main=one(n,'main','mlp_conditional3_mse','mlp_generic3_mse'),ng_ext=one(n,'external','mlp_conditional3_mse','mlp_generic3_mse'),ce_main=one(n,'main','mlp_generic3_ce','mlp_generic3_mse'),ce_ext=one(n,'external','mlp_generic3_ce','mlp_generic3_mse'),four_main=one(f,'main','conditional4','generic4'),four_ext=one(f,'external','conditional4','generic4'))
(H/'路由控制結果與收斂判斷.txt').write_text(body,encoding='utf8')
print(body)
