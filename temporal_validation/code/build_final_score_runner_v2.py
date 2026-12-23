from pathlib import Path
import ast,hashlib,json
H=Path(__file__).resolve().parent
p=H/'final_score_runner_v1.py';code=p.read_text(encoding='utf8')
code=code.replace('import score_kernel_v2 as kernel','import score_kernel_v2 as kernel\nimport frozen_analysis_v1 as analysis')
code=code.replace("MODULES=['final_score_runner_v1.py'","MODULES=['final_score_runner_v2.py','frozen_analysis_v1.py','paired_cluster_intervals_v1.py'")
code=code.replace("release=json.loads(raw);specs=bound_sources(release)","release=json.loads(raw);specs=bound_sources(release);analysis.validate(release)")
code=code.replace('metrics=[];groups=[];access=[]','metrics=[];groups=[];access=[];rosters={}')
needle="        # Verify this window's prediction snapshots again before its source read."
insert="""        roster=ledger[analysis.KEYS].drop_duplicates().sort_values(analysis.KEYS).reset_index(drop=True)
        if dataset in rosters:pd.testing.assert_frame_equal(rosters[dataset],roster,check_dtype=False)
        else:rosters[dataset]=roster
"""
code=code.replace(needle,insert+needle)
code=code.replace("    report=dict(status='COMPLETE_BOUND_SCORING_NO_MODEL_SELECTION'", "    grouped=pd.concat(groups,ignore_index=True)\n    intervals=analysis.analyze(release,grouped,rosters,metrics)\n    report=dict(status='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION'")
code=code.replace('uncertainty_intervals_computed=False,','uncertainty_intervals_computed=True,statistical_analysis=intervals,')
code=code.replace("Statistical inference and final claims require the frozen analysis protocol.","Intervals follow the frozen contrast families and remain approximate and conditional on these models and origins.")
code=code.replace("    pd.concat(groups,ignore_index=True).to_csv(output/'grouped_errors.csv',index=False)","    grouped.to_csv(output/'grouped_errors.csv',index=False)\n    (output/'intervals.json').write_text(json.dumps(intervals,ensure_ascii=False,indent=2),encoding='utf8')")
ast.parse(code);dest=H/'final_score_runner_v2.py'
assert not dest.exists();dest.write_text(code,encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(H/'final_score_runner_v2_derivation.json').write_text(json.dumps(dict(source_sha256=sha(p),output_sha256=sha(dest),changes=['Validate explicit complete analysis families before any source open','Bind two additional statistical implementations','Use complete metadata rosters across origins','Calculate every declared paired contrast and reconcile its point estimates to scoring metrics'],real_sources_read=False),indent=2),encoding='utf8')
