"""Retain the independently implemented metric/target loaders, change inventory only."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parent;source=ROOT.parent/'neural_gate_v1/score.py';out=ROOT/'score.py';assert not out.exists();text=source.read_text(encoding='utf8');before=hashlib.sha256(source.read_bytes()).hexdigest()
replacements=[
 ('Independent scorer for the complete frozen neural-gating inventory.','Independent scorer for the complete frozen five-expert inventory.'),
 ('COMPLETE28_NEURAL_ROUTER_FITS_AND70_FORECASTS','COMPLETE63_HURDLE_GATE_FITS_AND105_FORECASTS'),
 ("done['fits']==28 and len(done['predictions'])==70","done['fits']==63 and len(done['predictions'])==105"),
 ('len(set(actual))==70','len(set(actual))==105'),
 ("expected_columns=parent.META+['prediction_log'] if ds=='main' and arm=='half_hurdle_equal4' else [key,'prediction_log']","expected_columns=[key,'prediction_log']"),
 ("if arm=='half_hurdle_equal4':","if arm in ['hurdle','half_hurdle_equal4']:"),
 ("need(replays==42,'Incomplete control replay')","need(replays==35,'Incomplete control replay')"),
 ('COMPLETE70_NEURAL_GATING_AND_STRONG_CONTROL_SCORES','COMPLETE105_FIVE_EXPERT_GATING_AND_CONTROL_SCORES'),
 ("'new_model_fits':28","'new_model_fits':63"),
 ("'replayed_control_scores':42","'replayed_control_scores':replays"),
 ('SCORED_NEURAL_GATE','SCORED_FIVE_EXPERT_GATE')]
for old,new in replacements:assert old in text,old;text=text.replace(old,new)
start=text.index('    comparisons={}');end=text.index("    need(replays==35",start)
text=text[:start]+'''    comparisons={}
    for arm in NEW:
        refs=['equal3_chronos','equal4','half_hurdle_equal4','hurdle']
        if arm!='equal5':refs+=['equal5']
        if arm=='conditional5':refs+=['global5','generic5','conditional4']
        if arm.startswith('no_'):refs+=['conditional5']
        if arm=='head_conditional5':refs+=['conditional5','head_generic5']
        if arm=='head_generic5':refs+=['generic5']
        comparisons[arm]={}
        for ref in refs:comparisons[arm][ref]={'main':contrast(out/'main',ref,arm)[0],'external':paired_block_bootstrap(errors[ref],errors[arm])}
'''+text[end:]
ast.parse(text);out.write_text(text,encoding='utf8');assert hashlib.sha256(source.read_bytes()).hexdigest()==before
(ROOT/'scorer_derivation.json').write_text(json.dumps({'source':str(source),'source_sha256':before,'destination_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'preserved':'Exact target loading, identity checks, per-origin/strata/daily metrics and paired bootstrap calls; changed inventory and registered contrasts.','source_unchanged':True},indent=2),encoding='utf8');print('DERIVED_FIVE_EXPERT_SCORER')
