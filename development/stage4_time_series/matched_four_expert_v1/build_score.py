from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent;source=H.parent/'residual_stacking_v1/score.py'
text=source.read_text(encoding='utf8');replacements=[
 ('Score28 new nested stacking forecasts and21 controls after all predictions finish.','Score35 matched four-expert controls and21 reused controls after all predictions finish.'),
 ('from experiment import ARMS','from experiment import ARMS,NEW,CONTROLS'),
 ('COMPLETE49_STACKING_FORECASTS_28_FITS','COMPLETE56_MATCHED_FOUR_EXPERT_FORECASTS_35_FITS'),
 ("len(done['predictions'])==49","len(done['predictions'])==56"),
 ("for arm in ['equal4','half_hurdle_equal4','equal3_chronos']:","for arm in CONTROLS:"),
 ('for arm in ARMS[4:]:','for arm in NEW:'),
 ("refs=['equal4','global4','half_hurdle_equal4','equal3_chronos']","refs=CONTROLS"),
 ('COMPLETE49_NESTED_STACKING_COMPARISONS','COMPLETE56_MATCHED_FOUR_EXPERT_COMPARISONS'),
 ("'all28_new_forecasts_before_scoring':True","'all35_new_forecasts_before_scoring':True"),
 ("'gate_fits':28","'gate_fits':35")]
for old,new in replacements:
    assert text.count(old)==1,(old,text.count(old));text=text.replace(old,new)
needle="    write(out/'summary.json',"
assert text.count(needle)==1
extra="    main,_=contrast(out/'main','generic4','conditional4')\n    comparisons['conditional4_vs_generic4']={'main':main,'external':paired_block_bootstrap(external_errors['generic4'],external_errors['conditional4'])}\n"
text=text.replace(needle,extra+needle)
needle="    verify(done['pins']);verify(done['historical_expert_pins'])"
assert text.count(needle)==1
text=text.replace(needle,needle+"\n    expected={(ds,o,a) for ds,origins in r['origins'].items() for o in origins for a in ARMS}\n    actual=[(i['dataset'],i['origin'],i['arm']) for i in done['predictions']]\n    need(len(set(actual))==56 and set(actual)==expected,'Wrong forecast roster')")
(H/'score.py').write_text(text,encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(H/'scorer_derivation.json').write_text(json.dumps(dict(source=str(source),source_sha256=sha(source),generated_sha256=sha(H/'score.py'),replacements=replacements,
 added_checks=['Exact56 forecast roster','Direct conditional4 versus generic4 contrast'],raw_target_loading_and_metrics_unchanged=True),indent=2),encoding='utf8')
print('DERIVED_MATCHED56_SCORER')
