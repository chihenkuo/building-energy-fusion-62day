"""Versioned repair of duplicate daily-coverage keys; preserve all frozen v1 files."""
from pathlib import Path
import json,hashlib,importlib.util,datetime,py_compile
TS=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
helper='''
def merge_daily(coverage, summary):
    for key in coverage.keys() & summary.keys():
        need(coverage[key] == summary[key], 'Inconsistent daily coverage: '+key)
    return {**coverage, **summary}

'''
for label in ['native','floor','budget']:
    old=TS/f'timexl_{label}_review_v1';new=TS/f'timexl_{label}_review_v2'
    assert not new.exists();new.mkdir()
    parent=json.loads((old/'plan.json').read_text(encoding='utf-8'))
    for p,h in parent['pins'].items():assert sha(Path(p))==h,p
    s=(old/'report.py').read_text(encoding='utf-8')
    anchor='dict(origin=origin,arm=arm,**coverage,**summarize_daily(dr))'
    assert s.count(anchor)==1
    s=s.replace(anchor,'dict(origin=origin,arm=arm,**merge_daily(coverage,summarize_daily(dr)))')
    s=s.replace('\ndef preflight():',helper+'\ndef preflight():')
    (new/'report.py').write_text(s,encoding='utf-8')
    (new/'wait_report.py').write_bytes((old/'wait_report.py').read_bytes())
    py_compile.compile(str(new/'report.py'),doraise=True)
    spec=importlib.util.spec_from_file_location(f'repaired_{label}',new/'report.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    f=r.pd.DataFrame(dict(row_id=range(47),stream_id='s1',floor=1,load_type='light',timestamp_source=r.pd.date_range('2019-01-01',periods=47,freq='h'),actual_kw=2.,prediction_kw=3.))
    dr,coverage=r.daily_rows(f);d=r.merge_daily(coverage,r.summarize_daily(dr))
    assert d['complete_stream_days']==1 and d['observed_stream_days']==2 and d['incomplete_observed_stream_days']==1
    assert d['daily_energy_mae_kwh']==24 and d['daily_peak_mae_kw']==1
    empty,cov=r.daily_rows(f.iloc[:23]);assert r.merge_daily(cov,r.summarize_daily(empty))['complete_stream_days']==0
    try:r.merge_daily({'complete_stream_days':1},{'complete_stream_days':2})
    except ValueError:pass
    else:raise AssertionError('Inconsistent coverage accepted')
    if label=='native':r.preflight();barrier='COMPLETE_NATIVE_ROSTER_VERIFIED'
    else:
        try:r.preflight()
        except ValueError as e:
            assert 'INCOMPLETE_' in str(e);barrier='INCOMPLETE_STUDY_REJECTED'
        else:raise AssertionError('Unexpected completed study')
    checks=dict(status='PASS_DAILY_COMPLETE_INCOMPLETE_EMPTY_AND_CONFLICT_FIXTURES',barrier=barrier,project_targets_read=False,
        source_pins={str(new/'report.py'):sha(new/'report.py'),str(Path(__file__)):sha(Path(__file__))})
    (new/'repair_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    parent['pins'].update({str(p):sha(p) for p in [old/'plan.json',new/'report.py',new/'wait_report.py',new/'repair_checks.json',Path(__file__)]})
    parent.update(parent_plan=str(old/'plan.json'),repair='Merge equal overlapping daily keys with an explicit consistency check. No change to predictions, scoring, cohorts, resampling or contrasts.',
        repair_created=datetime.datetime.now().astimezone().isoformat(),original_files_modified=False)
    (new/'plan.json').write_text(json.dumps(parent,ensure_ascii=False,indent=2),encoding='utf-8')
    print(label,sha(new/'plan.json'),flush=True)
