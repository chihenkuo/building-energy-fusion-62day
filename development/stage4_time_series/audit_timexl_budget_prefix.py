"""Snapshot one live extension curve and verify its original200-step logged prefix."""
from pathlib import Path
import hashlib,json,datetime,psutil
TS=Path(__file__).resolve().parent
OUT=TS/'timexl_budget_prefix_audit_v1'
NATIVE=TS/'timexl_numeric_v1';EXT=TS/'timexl_numeric_budget800_v1'
REL=Path('runs/run_v1/main/2016-07-01_TimeXLNumAdapt_meter0')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
controller=psutil.Process(52912)
assert abs(controller.create_time()-1791584103.3239963)<.01
children=[dict(pid=p.pid,created=p.create_time(),cpu_seconds=sum(p.cpu_times()[:2])) for p in controller.children(recursive=True)]
assert children
receipt=read(NATIVE/REL/'result.json');original=NATIVE/REL/'selection_curve.jsonl'
assert receipt['artifact_pins'][str(original)]==sha(original)
assert receipt['details']['selected_steps']==200 and not receipt['outer_target_values_read']
raw=(EXT/REL/'selection_curve.jsonl').read_bytes()
end=raw.rfind(b'\n')+1;assert end>0
captured=raw[:end]
a=[json.loads(x) for x in original.read_text(encoding='utf-8').splitlines() if x.strip()]
b=[json.loads(x) for x in captured.decode('utf-8').splitlines() if x.strip()]
assert a==b[:len(a)] and max(x['step'] for x in a)==200
assert max(x['step'] for x in b)>200
validation=[x for x in b if x['phase']=='validation' and 'ptl/val_loss' in x]
assert validation
OUT.mkdir(exist_ok=False)
(OUT/'extension_curve_snapshot.jsonl').write_bytes(captured)
(OUT/'original_curve_snapshot.jsonl').write_bytes(original.read_bytes())
summary=dict(status='PASS_ONE_LIVE_EXTENSION_EXACT_LOGGED200_STEP_PREFIX',time=datetime.datetime.now().astimezone().isoformat(),
    scope='Only main2016-07-01 TimeXLNumAdapt meter0 selector. No claim about other47jobs or final extension outcomes.',
    original_records=len(a),extension_snapshot_records=len(b),extension_snapshot_max_step=max(x['step'] for x in b),
    original_logged_prefix_exact=True,original_final_validation=read(NATIVE/REL/'selected_steps.json')['best_validation_loss'],
    latest_extension_validation=validation[-1]['ptl/val_loss'],latest_extension_validation_step=validation[-1]['step'],
    controller_pid=controller.pid,controller_created=controller.create_time(),live_children=children,
    source_pins={str(p):sha(p) for p in [original,NATIVE/REL/'result.json',NATIVE/'release_v1.json',EXT/'release_v1.json',Path(__file__)]},
    snapshot_pins={str(p):sha(p) for p in OUT.iterdir()},
    project_targets_read=False,new_fits=0,convergence_proven=False,extension_complete=False,
    caveat='Exact equality of periodically logged records does not prove all intermediate tensors or every training job are identical.')
(OUT/'validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
text=['800步訓練的前200步重現檢查','',
    '範圍僅為主資料2016-07-01、meter0、TimeXL數值改編版的第一個實際選模工作。',
    f'原始 {len(a)} 筆週期性訓練／驗證紀錄，在800步實驗的前綴中全部完全相同。',
    f'本次快照已到第 {summary["extension_snapshot_max_step"]} 步；原始200步驗證損失 {summary["original_final_validation"]:.9f}，最新驗證損失 {summary["latest_extension_validation"]:.9f}。',
    '這支持該工作的訓練預算消融保持原始訓練軌跡，但不代表所有中間張量、其他47工作或最終誤差都已驗證。',
    '延伸工作仍在執行；目前不能宣稱收斂、外部改善或完成800步研究。',
    '只讀訓練紀錄與結果收據，未讀取目標陣列或修改任何訓練程序。']
(OUT/'訓練前綴重現檢查.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps({k:summary[k] for k in ['status','original_records','extension_snapshot_records','extension_snapshot_max_step','original_final_validation','latest_extension_validation']},ensure_ascii=False))
