from pathlib import Path
import sys,datetime,py_compile,psutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import read,write,sha,verify,need
parent=ROOT.parent/'timexl_numeric_v1'
original=read(parent/'release_v1.json');need(sha(parent/'release_v1.json')=='6f35985459aa8db8143c56688e37add29fb1acecaa80ad74bbcafc9a09f4a72d','Changed original release')
verify(original['pins']);checks=read(ROOT/'backend_checks.json');verify(checks['source_pins'])
need(all(x['synthetic_steps']==225 for x in checks['results']),'Missing extended-step checks')
log=(ROOT/'backend_check.log').read_text(encoding='utf-8-sig')
need(log.count('max_steps=225')==2,'Both synthetic training runs must reach225 steps')
derivation=read(ROOT/'derivation.json');verify(derivation['parent_pins'])
need(sha(Path(derivation['trigger_audit']))==derivation['trigger_sha256'],'Changed budget trigger')
for name in ['score_main.py','score_external.py','sequence_job_cpu.py']:
    need(sha(ROOT/name)==sha(parent/name),'Changed boundary or scoring:'+name)
src=(parent/'models.py').read_text(encoding='utf-8')
need((ROOT/'models.py').read_text(encoding='utf-8')==src.replace('def make_model(family,*,steps=200,','def make_model(family,*,steps=800,'),'Architecture or optimizer changed')
src=(ROOT.parent/'sequence_models_v2.py').read_text(encoding='utf-8')
need((ROOT/'sequence_models_budget800.py').read_text(encoding='utf-8')==src.replace('need(0<steps<=200,','need(0<steps<=800,').replace("'budget_cap_binding':steps==200","'budget_cap_binding':steps==800"),'Unexpected trainer difference')
from models import make_model,FAMILIES
for family in FAMILIES:
    model=make_model(family)
    need(model.max_steps==800 and model.val_check_steps==25,'Wrong default budget or cadence')
process=psutil.Process(16600);need(abs(process.create_time()-1791580513.8065944)<.01,'Original controller identity changed')
pins=dict(original['pins']);pins[str((parent/'release_v1.json').resolve())]=sha(parent/'release_v1.json')
for p in list(ROOT.glob('*.py'))+[ROOT/'backend_checks.json',ROOT/'backend_check.log',ROOT/'derivation.json',Path(derivation['trigger_audit'])]:
    if p.suffix=='.py':py_compile.compile(str(p),doraise=True)
    pins[str(p.resolve())]=sha(p)
verify(pins)
packet={**original,'status':'FROZEN48_PAIRED800_STEP_BUDGET_SENSITIVITY_JOBS','pins':pins,
    'created_at':datetime.datetime.now().astimezone().isoformat(),'selector_budget_steps':800,
    'predecessor_pid':process.pid,'predecessor_created':process.create_time(),
    'original_release_sha256':sha(parent/'release_v1.json'),
    'scope':'Convergence sensitivity for both numerical TimeXL-inspired and matched CNN arms; independent new fits, unchanged architecture and data.',
    'trigger':'15 completed original jobs all selected200 steps and all had a decreasing final validation interval; prior-horizon diagnostics only.',
    'budget_selection':'800 fixed for both arms before original outer accuracy is scored; no outer metric budget selection.',
    'distinctions':[x.replace('Single seed and200 selector steps','Single seed and800 selector steps') for x in original['distinctions']],
    'primary_promoted':False,'final_test_read':False}
write(ROOT/'release_v1.json',packet)
print('FROZEN',sha(ROOT/'release_v1.json'),flush=True)
