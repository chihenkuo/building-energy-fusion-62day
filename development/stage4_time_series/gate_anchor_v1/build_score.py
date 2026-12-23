from experiment import *
source=(PARENT/'score.py').read_text(encoding='utf8')
changes=[
 ('Score all28 two-expert forecasts only after every forecast completes.','Score14 new anchor forecasts and28 unchanged controls after all predictions finish.'),
 ("'COMPLETE28_TWO_EXPERT_FORECASTS'","'COMPLETE14_NEW_ANCHOR_FORECASTS_AND28_CONTROLS'"),
 ("len(done['predictions'])==28","len(done['predictions'])==42"),
 ("replay=pd.read_csv(HERE/'reliability_hybrid_v1/scoring_v1/per_origin.csv')","replay=pd.read_csv(HERE/'learned_two_expert_v1/gate_scoring_v1/per_origin.csv')"),
 ("for arm in ['half_control']:","for arm in ['half_control','global2','generic2','conditional2']:"),
 ("for arm in ARMS[1:]:","for arm in ARMS[4:]:"),
 ("        refs=['half_control']\n        if arm.startswith('no_'):refs+=['conditional3']\n        elif arm=='conditional2':refs+=['global2','generic2']\n        elif arm=='conditional4':refs+=['global4']", "        refs=['half_control','generic2'] if arm=='uniform_generic2' else ['half_control','conditional2','uniform_generic2']"),
 ("'COMPLETE28_TWO_EXPERT_ABLATION_COMPARISON'","'COMPLETE42_UNIFORM_REFERENCE_ABLATION_COMPARISONS'"),
 ("'all28_forecasts_before_new_scoring':True,'gate_fits':21","'all14_new_forecasts_before_scoring':True,'unchanged_control_forecasts':28,'gate_fits':14"),
]
for before,after in changes:
    need(source.count(before)==1,'Ambiguous adaptation: '+before);source=source.replace(before,after)
with (ROOT/'score.py').open('x',encoding='utf8') as f:f.write(source)
write(ROOT/'scorer_derivation.json',dict(parent_sha256=sha(PARENT/'score.py'),output_sha256=sha(ROOT/'score.py'),replacements=changes))
