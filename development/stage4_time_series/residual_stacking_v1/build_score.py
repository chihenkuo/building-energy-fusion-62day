from experiment import *
source=(TS/'lstm_fusion_v1/score.py').read_text(encoding='utf8')
changes=[
 ('Score14 new LSTM fixed mixtures and21 controls after all predictions finish.','Score28 new nested stacking forecasts and21 controls after all predictions finish.'),
 ("'COMPLETE35_FIXED_LSTM_FUSION_FORECASTS'","'COMPLETE49_STACKING_FORECASTS_28_FITS'"),
 ("len(done['predictions'])==35","len(done['predictions'])==49"),
 ("for arm in ['equal4','half_hurdle_equal4','lstm_native']:","for arm in ['equal4','half_hurdle_equal4','equal3_chronos']:"),
 ("for arm in ARMS[3:]:","for arm in ARMS[4:]:"),
 ("refs=['equal4','half_hurdle_equal4','lstm_native']","refs=['equal4','global4','half_hurdle_equal4','equal3_chronos']"),
 ("'COMPLETE35_FIXED_LSTM_FUSION_COMPARISONS'","'COMPLETE49_NESTED_STACKING_COMPARISONS'"),
 ("'all14_new_forecasts_before_scoring':True","'all28_new_forecasts_before_scoring':True"),
 ("'gate_fits':0","'gate_fits':28"),
]
for before,after in changes:
    need(source.count(before)==1,'Ambiguous adaptation: '+before);source=source.replace(before,after)
with (ROOT/'score.py').open('x',encoding='utf8') as f:f.write(source)
write(ROOT/'scorer_derivation.json',dict(parent_sha256=sha(TS/'lstm_fusion_v1/score.py'),output_sha256=sha(ROOT/'score.py'),replacements=changes))
