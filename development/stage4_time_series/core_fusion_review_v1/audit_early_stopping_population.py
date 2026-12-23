"""Count cleaning-policy exclusions in actual legacy selector metadata only."""
from pathlib import Path
from datetime import datetime
import json,hashlib
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={};records=[]
for origin,part in [('2016-06-01','first_seed'),('2016-07-01','pilot_july'),('2016-08-01','first_seed')]:
    root=R/'stage3/forward_validation_runner/runs/run_v1'/part/origin/'prepared'
    mp=root/'manifest.json';m=json.loads(mp.read_text(encoding='utf8'));pins[str(mp)]=sha(mp)
    spec=m['roles']['inner_es']['metadata'];p=root/spec['path']
    assert sha(p)==spec['sha256'];pins[str(p)]=sha(p)
    f=pd.read_parquet(p,columns=['original_row_id','building_id','meter','site_id','timestamp'])
    assert len(f)==300000 and f.original_row_id.is_unique
    assert f.timestamp.ge(pd.Timestamp(origin)-pd.Timedelta(days=28)).all() and f.timestamp.lt(pd.Timestamp(origin)).all()
    early=f.meter.eq(0)&f.building_id.le(104)&f.timestamp.lt('2016-05-20')
    building=f.building_id.eq(1099)
    assert not (early&building).any()
    if early.any():assert f.loc[early,'site_id'].eq(0).all()
    records.append(dict(origin=origin,selector_rows=len(f),early_site0_electricity_rows=int(early.sum()),
        excluded_building1099_rows=int(building.sum()),union_rows=int((early|building).sum()),
        union_percent=float(100*(early|building).mean()),
        interpretation='Present in actual legacy early-stop sample; excluded by the full-refit/historical-panel cleaning rule.'))
for p in [R/'stage3/forward_validation_runner/forward_core.py',H.parent/'prepare_main.py',
          H.parent/'learned_hybrid_v1/prepare.py',H.parent/'learned_hybrid_v3/tree_worker.py',Path(__file__)]:pins[str(p)]=sha(p)
result=dict(status='PASS_THREE_ACTUAL_EARLY_STOP_METADATA_POPULATIONS',checked_at=datetime.now().astimezone().isoformat(),
    source_pins=pins,records=records,target_values_read=False,predictions_changed=False,new_fits=0,
    limitations=['This quantifies population mismatch, not its effect on selected rounds or outer accuracy.',
                 'No claim that this mismatch caused the observed conditional-gate or stacking failure.',
                 'Existing frozen experiments remain unchanged; a final independent protocol should explicitly bind one consistent selection/refit cleaning policy.'])
with (H/'early_stopping_population_audit.json').open('x',encoding='utf8') as out:json.dump(result,out,ensure_ascii=False,indent=2)
lines=['LightGBM早停資料清理差異的範圍核對','',
 '僅讀取已保存的早停metadata，沒有讀取能耗值或重訓。三個外層起點各使用300000列早停樣本。']
for x in records:lines.append(f"{x['origin']}：已被訓練清理規則排除、但仍進入原早停樣本的列數為{x['union_rows']}（{x['union_percent']:.4f}%）；其中早期site0電力{x['early_site0_electricity_rows']}列，building1099為{x['excluded_building1099_rows']}列。")
lines += ['', '歷史校準的樹模型從已清理的歷史panel建立早停樣本；與原外層基線的raw早停樣本不同。這個差異先前已披露，本次將其量化。',
 '不能把差異直接當成融合失敗的原因，也不能据此更改正在執行的固定實驗。',
 '最終獨立驗證release應明訂一致的早停與重訓清理規則，並在解封前用相同規則綁定候選和對照。既有開發結果保留原始協定與此限制。']
(H/'早停資料清理差異核對.txt').write_text('\n'.join(lines).replace('据此','據此')+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='source_pins'},ensure_ascii=False))
