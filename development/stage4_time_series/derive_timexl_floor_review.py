from pathlib import Path
import hashlib,json,re,py_compile
TS=Path(__file__).resolve().parent;SRC=TS/'timexl_budget_review_v1';DST=TS/'timexl_floor_review_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def swap(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
assert not DST.exists();DST.mkdir();pins={}
for name in ['report.py','check_report.py','wait_report.py','freeze.py']:
    p=SRC/name;pins[str(p)]=sha(p);s=p.read_text(encoding='utf-8')
    if name=='report.py':
        s=swap(s,'Matched architecture x training-budget comparison','Matched architecture x target-scale conditioning comparison')
        s=swap(s,"EXPS={200:TS/'timexl_numeric_v1',800:TS/'timexl_numeric_budget800_v1'}","EXPS={'native':TS/'timexl_numeric_v1','floor01':TS/'timexl_numeric_floor_v1'}")
        s=s.replace('TimeXLNumAdapt_200','TimeXLNumAdapt_native').replace('MatchedConvReg_200','MatchedConvReg_native')
        s=s.replace('TimeXLNumAdapt_800','TimeXLNumAdapt_floor01').replace('MatchedConvReg_800','MatchedConvReg_floor01')
        s=swap(s,"selected['steps']==d['selected_steps']<=budget","selected['steps']==d['selected_steps']<=200")
        anchor="need(selected['steps']==d['selected_steps']<=200,'Invalid selected steps')"
        s=swap(s,anchor,anchor+"\n            if budget=='floor01':need(d['target_scale_floor']==.1 and d['target_floor_applied_on_reload'],'Missing floor recipe')\n            else:need('target_scale_floor' not in d,'Unexpected baseline floor')")
        s=s.replace('TimeXL 數值原型模組與訓練預算配對比較','TimeXL 數值原型模組與目標尺度下限配對比較')
        s=s.replace('四組：原型模組／配對 CNN × 200／800 步上限。相同架構配對、種子、學習率與固定 fallback。實際步數依預測起點之前驗證資料選定。',
            '四組：原型模組／配對 CNN × 原生標準化／目標尺度下限0.1。各組200步上限、相同種子、學習率及固定fallback；實際步數依歷史驗證選定。')
        s=s.replace('原型相對 CNN 的效果必須在同一預算比較，800 步上限亦不保證收斂。','原型相對CNN的效果須在相同前處理比較；各组仍受200步上限限制。'.replace('组','組'))
        s=s.replace('800 步方案由內層曲線問題提出，而非根據外部評分調整。','尺度下限由歷史訓練窗診斷提出，0.1沿用既有conditioning對照；未依本次外部評分搜尋。此改動同時影響輸入縮放及不同視窗的訓練損失加權。')
        s=s.replace('數值原型與訓練預算配對結果.txt','數值原型與尺度下限配對結果.txt')
        s=s.replace('COMPLETE_PAIRED_ARCHITECTURE_BUDGET_REVIEW','COMPLETE_PAIRED_ARCHITECTURE_FLOOR_REVIEW')
        s=re.sub(r'\bbudget\b','condition',s)
    if name=='freeze.py':
        s=s.replace('psutil.Process(10232)','psutil.Process(46284)').replace('1791581801.0596125','1791582518.4431655')
        s=s.replace('FROZEN_TWO_ARCHITECTURES_TWO_BUDGETS_16_PAIRED_CONTRASTS','FROZEN_TWO_ARCHITECTURES_TWO_NORMALIZATIONS_16_PAIRED_CONTRASTS')
        s=s.replace("r.TS/'panel.py']","r.TS/'panel.py',ROOT/'derivation.json']")
    if name in ['report.py','check_report.py']:s=s.replace('INCOMPLETE_BUDGET_','INCOMPLETE_CONDITION_')
    if name=='wait_report.py':
        s=s.replace('WAITING_FOR_BOTH_BUDGET_STUDIES','WAITING_FOR_NATIVE_AND_FLOORED_STUDIES').replace('COMPLETE_BUDGET_REVIEW','COMPLETE_FLOOR_REVIEW')
    (DST/name).write_text(s,encoding='utf-8');py_compile.compile(str(DST/name),doraise=True)
assert all(sha(Path(p))==h for p,h in pins.items())
(DST/'derivation.json').write_text(json.dumps(dict(parent_source_pins=pins,
    differences='Compare native200 versus floor0.1 at200 steps for both architectures; require floor recipe and original no-floor receipt; fixed48job study barrier retained.',
    scorer_and_resampling_algorithms_unchanged=True,original_files_modified=False),ensure_ascii=False,indent=2),encoding='utf-8')
print(DST)
