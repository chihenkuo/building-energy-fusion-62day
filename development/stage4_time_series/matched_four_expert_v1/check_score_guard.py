"""Synthetic fail-closed scoring guards; never accesses project outcomes."""
import importlib.util,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('matched_score_guard',H/'score.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
root=H/'score_guard_checks';root.mkdir(exist_ok=False);m.ROOT=root
release={'pins':{},'origins':{'main':['2016-06-01']}}
(root/'release.json').write_text(json.dumps(release),encoding='utf8');digest=hashlib.sha256((root/'release.json').read_bytes()).hexdigest()
def forbid(*a,**kw):raise AssertionError('Unexpected target or comparison access')
m.packet=forbid;m.load_score_targets=forbid;m.reference=forbid
checked=[]
for name,items,expected in [('incomplete',[],'Incomplete forecasts'),('duplicated',[dict(dataset='main',origin='2016-06-01',arm='equal4')]*56,'Wrong forecast roster')]:
    done=dict(status='COMPLETE56_MATCHED_FOUR_EXPERT_FORECASTS_35_FITS',predictions=items,release_sha256=digest,pins={},historical_expert_pins={})
    (root/'prediction_completion.json').write_text(json.dumps(done),encoding='utf8')
    try:m.score(digest)
    except ValueError as e:assert expected in str(e)
    else:raise AssertionError('Invalid completion accepted')
    assert not (root/'gate_scoring_v1').exists();checked.append(name)
result=dict(status='PASS_INCOMPLETE_AND_DUPLICATE_FORECAST_REJECTION_BEFORE_SCORING',synthetic_cases=checked,project_target_reads=0,
 source_pins={str(H/'score.py'):hashlib.sha256((H/'score.py').read_bytes()).hexdigest(),str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
(H/'score_guard_checks.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result['status'])
