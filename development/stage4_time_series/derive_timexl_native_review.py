"""Derive a stand-alone completed-native-study review without editing frozen parents."""
from pathlib import Path
import hashlib,json,py_compile
TS=Path(__file__).resolve().parent
SRC=TS/'timexl_floor_review_v1';DST=TS/'timexl_native_review_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def swap(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
assert not DST.exists();DST.mkdir();pins={}
for name in ['report.py','check_report.py','freeze.py','wait_report.py']:
    p=SRC/name;pins[str(p)]=sha(p);s=p.read_text(encoding='utf-8')
    if name=='report.py':
        s=swap(s,"EXPS={'native':TS/'timexl_numeric_v1','floor01':TS/'timexl_numeric_floor_v1'}","EXPS={'native':TS/'timexl_numeric_v1'}")
        start=s.index('PAIRS=');end=s.index('\nORIGINS=',start)
        s=s[:start]+"PAIRS=[('TimeXLNumAdapt_native','MatchedConvReg_native')]+[(a,'reference') for a in ARMS]"+s[end:]
        s=s.replace('for BOTH budgets','for the entire native study')
        s=s.replace("len(cost)==96","len(cost)==48").replace("len(q)==5","len(q)==3").replace("len(f)==35","len(f)==21").replace("len(checked)==16","len(checked)==6")
        s=s.replace('checked16_contrasts.csv','checked6_contrasts.csv')
        s=s.replace('TimeXL 數值原型模組與目標尺度下限配對比較','TimeXL 數值原型模組與配對 CNN 比較')
        s=s.replace('四組：原型模組／配對 CNN × 原生標準化／目標尺度下限0.1。各組200步上限、相同種子、學習率及固定fallback；實際步數依歷史驗證選定。','兩組：原型模組／配對 CNN，皆使用原生標準化、200步上限、相同種子、學習率及固定fallback；實際步數依歷史驗證選定。')
        s=s.replace('兩批共 96 個預測工作、192 次 selector/refit 訓練；這不是 192 個獨立隨機種子。','全批 48 個預測工作、96 次 selector/refit 訓練；這不是 96 個獨立隨機種子。')
        s=s.replace('這 16 個比較','這 6 個比較')
        s=s.replace('尺度下限由歷史訓練窗診斷提出，0.1沿用既有conditioning對照；未依本次外部評分搜尋。此改動同時影響輸入縮放及不同視窗的訓練損失加權。','尺度下限與800步訓練另列後續配對消融；本報告未納入尚未完成的工作。')
        s=s.replace('數值原型與尺度下限配對結果.txt','數值原型與配對CNN結果.txt')
        s=s.replace('PASS35_SCORE_CELLS_16_PAIRED_CONTRASTS_96_JOB_COSTS','PASS21_SCORE_CELLS_6_PAIRED_CONTRASTS_48_JOB_COSTS')
        s=s.replace('COMPLETE_PAIRED_ARCHITECTURE_FLOOR_REVIEW','COMPLETE_NATIVE_ARCHITECTURE_REVIEW')
        s=s.replace('Matched architecture x target-scale conditioning comparison','Native prototype versus matched convolution architecture comparison')
    elif name=='freeze.py':
        s=s.replace('psutil.Process(46284)','psutil.Process(16600)').replace('1791582518.4431655','1791580513.8065944')
        s=s.replace('FROZEN_TWO_ARCHITECTURES_TWO_NORMALIZATIONS_16_PAIRED_CONTRASTS','FROZEN_NATIVE_TWO_ARCHITECTURES_6_PAIRED_CONTRASTS')
        s=s.replace('score_cells=35,training_jobs=96,model_fits_in_source_studies=192','score_cells=21,training_jobs=48,model_fits_in_source_studies=96')
        s=s.replace('both48job studies finish and are independently scored','the entire native48job study finishes and is independently scored')
    elif name=='wait_report.py':
        s=s.replace('WAITING_FOR_NATIVE_AND_FLOORED_STUDIES','WAITING_FOR_COMPLETE_NATIVE_STUDY').replace('COMPLETE_FLOOR_REVIEW','COMPLETE_NATIVE_REVIEW')
    else:s=s.replace('Both studies unexpectedly complete','Native study unexpectedly complete')
    (DST/name).write_text(s,encoding='utf-8');py_compile.compile(str(DST/name),doraise=True)
assert all(sha(Path(p))==h for p,h in pins.items())
(DST/'derivation.json').write_text(json.dumps(dict(parent_source_pins=pins,
    differences='Restrict to two native200 architectures:21score cells,6paired contrasts,48job costs. Retain complete48job barrier, original score replay, masks, resampling and daily cohorts.',
    original_files_modified=False),ensure_ascii=False,indent=2),encoding='utf-8')
print(DST)
