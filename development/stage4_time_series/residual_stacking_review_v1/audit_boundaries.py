"""Read-only audit of all calibration/forecast panel coordinates, not outcomes."""
import sys, json, hashlib, datetime, gc
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
TS=ROOT.parent
EXP=TS/'residual_stacking_v1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def need(ok,message):
    if not ok:raise ValueError(message)

def main():
    out=ROOT/'boundary_results';out.mkdir(exist_ok=False)
    release=read(EXP/'release.json');prep_path=TS/'learned_hybrid_v3/preparation_completion_v1.json'
    prep=read(prep_path);cases=prep['cases'];need(len(cases)==14,'Wrong case count')
    records=[];pins={str(p):sha(p) for p in [Path(__file__),EXP/'release.json',prep_path]}
    tasks=[(c['dataset'],c['outer_origin'],'inner',Path(c['panel']),c) for c in cases]
    for ds,origins in release['origins'].items():
        for origin in origins:
            tasks.append((ds,origin,'outer',TS/('prepared_main' if ds=='main' else 'external_v1/prepared')/origin,None))
    need(len(tasks)==21,'Wrong panel count')
    for ds,outer,role,panel,case in tasks:
        path=panel/'manifest.json';m=read(path);pins[str(path)]=sha(path)
        need(str(path) in release['pins'] and pins[str(path)]==release['pins'][str(path)],'Changed panel manifest')
        origin=pd.Timestamp(m['origin']);history_start=pd.Timestamp(m['history_start']);end=origin+pd.Timedelta(hours=m['horizon_hours'])
        need(history_start+pd.Timedelta(hours=m['history_hours'])==origin,'History overlaps forecast or has coordinate gap')
        need(m['context_hours']==672 and m['horizon_hours']==1488,'Changed time geometry')
        if case:
            need(origin==pd.Timestamp(case['inner_origin']),'Wrong calibration origin')
            need(end==pd.Timestamp(case['inner_end_exclusive']) and end<=pd.Timestamp(outer),'Calibration extends beyond outer origin')
            need(pd.Timestamp(outer)-origin==pd.Timedelta(days=case['offset_days']),'Wrong calibration lag')
        else:need(origin==pd.Timestamp(outer),'Wrong outer origin')
        meta_path=panel/'future_mapping.parquet';cat_path=panel/'catalog.parquet'
        for p in [meta_path,cat_path]:
            pins[str(p)]=sha(p);need(pins[str(p)]==m['artifact_pins'][str(p)],'Changed coordinate file')
        meta=pd.read_parquet(meta_path,columns=['original_row_id','series_index','horizon_hour','timestamp'])
        cat=pd.read_parquet(cat_path,columns=['series_index','sequence_eligible'])
        need(len(cat)==m['streams'] and cat.series_index.is_unique,'Catalog mismatch')
        need(len(meta)==m['outer_rows'] and meta.original_row_id.is_unique,'Forecast row mismatch')
        need(meta.horizon_hour.between(0,1487).all(),'Invalid forecast horizon')
        need(meta.series_index.isin(cat.series_index).all(),'Unknown stream')
        np.testing.assert_array_equal(meta.timestamp.to_numpy(),(origin+pd.to_timedelta(meta.horizon_hour,unit='h')).to_numpy())
        need(meta.timestamp.min()>=origin and meta.timestamp.max()<end,'Forecast coordinate boundary')
        if case:
            need(len(meta)==len(cat)*1488,'Calibration grid not dense')
            need(not meta.duplicated(['series_index','horizon_hour']).any(),'Duplicate calibration coordinate')
        for name in ['past_log.npy','past_mask.npy']:
            # mmap header/shape only; never decode future labels or calibration targets.
            a=np.load(panel/name,mmap_mode='r');need(a.shape==(len(cat),m['history_hours']),'History shape mismatch')
            if name=='past_mask.npy':need(a.dtype==bool,'Wrong history mask dtype')
            del a
        records.append(dict(dataset=ds,outer_origin=outer,role=role,origin=str(origin),history_start=str(history_start),
            history_last=str(origin-pd.Timedelta(hours=1)),forecast_last=str(meta.timestamp.max()),forecast_end_exclusive=str(end),
            rows=len(meta),streams=len(cat),eligible_streams=int(cat.sequence_eligible.sum()),
            calibration_gap_hours=float((pd.Timestamp(outer)-end)/pd.Timedelta(hours=1)) if case else None))
        print('CHECKED',ds,outer,role,origin,flush=True)
        del meta,cat;gc.collect()
    pd.DataFrame(records).to_csv(out/'all21_panel_boundaries.csv',index=False)
    report=['殘差修正與條件融合：實際資料時間邊界檢核','',
        '已核對14個歷史校準資料面板與7個外層預測面板的全部預測座標。',
        '每個歷史面板的校準區間終點均不晚於自己的外層預測起點；歷史輸入的宣告終點、陣列維度、未來時間戳、預測步數與資料列索引一致。',
        '兩個內層起點分別提前90日、62日，各預測62日，彼此重疊34日。因此它們不是兩組獨立樣本；後續起點也可能合法使用較早外層評分期間、但早於自身起點的觀測。',
        '檢核讀取manifest、catalog與future_mapping，歷史陣列僅以mmap讀取形狀和型別；未開啟私有校準標籤檔，也未讀取外層預測區間的目標值。',
        '此結果證明座標及已凍結檔案的一致性，不能單靠它證明來源資料每筆量測時間正確、基礎模型預訓練獨立，或整个專案從未存在洩漏。',
        '方法仍屬適應式開發；不構成模型優越性、最終測試或創新性的證據。']
    p=out/'資料時間邊界檢核_20261010.txt';p.write_text('\n'.join(report)+'\n',encoding='utf8')
    result=dict(status='PASS14_CALIBRATION_AND7_OUTER_COORDINATE_BOUNDARIES',checked_panels=len(records),
        checked_future_coordinate_rows=sum(r['rows'] for r in records),source_pins=pins,
        output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()},
        private_calibration_targets_opened=False,outer_target_values_read=False,new_model_fits=0,
        created_at=datetime.datetime.now().astimezone().isoformat())
    (out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(result['status'],result['checked_future_coordinate_rows'],flush=True)

if __name__=='__main__':main()
