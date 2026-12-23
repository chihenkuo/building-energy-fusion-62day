from experiment import *
source=(TS/'gate_anchor_v1/score.py').read_text(encoding='utf8')
changes=[
 ('Score14 new anchor forecasts and28 unchanged controls after all predictions finish.','Score14 new LSTM fixed mixtures and21 controls after all predictions finish.'),
 ("'COMPLETE14_NEW_ANCHOR_FORECASTS_AND28_CONTROLS'","'COMPLETE35_FIXED_LSTM_FUSION_FORECASTS'"),
 ("len(done['predictions'])==42","len(done['predictions'])==35"),
 ("replay=pd.read_csv(HERE/'learned_two_expert_v1/gate_scoring_v1/per_origin.csv')","replay=pd.read_csv(ROOT/'control_replay.csv')"),
 ("for arm in ['half_control','global2','generic2','conditional2']:","for arm in ['equal4','half_hurdle_equal4','lstm_native']:"),
 ("for arm in ARMS[4:]:","for arm in ARMS[3:]:"),
 ("refs=['half_control','generic2'] if arm=='uniform_generic2' else ['half_control','conditional2','uniform_generic2']","refs=['equal4','half_hurdle_equal4','lstm_native']"),
 ("'COMPLETE42_UNIFORM_REFERENCE_ABLATION_COMPARISONS'","'COMPLETE35_FIXED_LSTM_FUSION_COMPARISONS'"),
 ("'unchanged_control_forecasts':28,'gate_fits':14","'unchanged_control_forecasts':21,'gate_fits':0"),
]
for before,after in changes:
    need(source.count(before)==1,'Ambiguous adaptation: '+before);source=source.replace(before,after)
with (ROOT/'score.py').open('x',encoding='utf8') as f:f.write(source)
write(ROOT/'scorer_derivation.json',dict(parent_sha256=sha(TS/'gate_anchor_v1/score.py'),output_sha256=sha(ROOT/'score.py'),replacements=changes))
