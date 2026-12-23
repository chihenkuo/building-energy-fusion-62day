from experiment import *
source=OLD/'score.py';s=source.read_text(encoding='utf8')
replacements={
 'Score14 new LSTM fixed mixtures and21 controls':'Score7 new fixed interaction mixtures and21 controls',
 'COMPLETE35_FIXED_LSTM_FUSION_FORECASTS':'COMPLETE28_FIXED_INTERACTION_FORECASTS',
 "len(done['predictions'])==35":"len(done['predictions'])==28",
 "['equal4','half_hurdle_equal4','lstm_native']":"['equal4','equal5_lstm','half_hurdle_equal4']",
 'COMPLETE35_FIXED_LSTM_FUSION_COMPARISONS':'COMPLETE28_FIXED_INTERACTION_COMPARISONS',
 'all14_new_forecasts_before_scoring':'all7_new_forecasts_before_scoring',
}
for a,b in replacements.items():
    need(a in s,'Missing derivation anchor '+a);s=s.replace(a,b)
(ROOT/'score.py').write_text(s,encoding='utf8')
write(ROOT/'scorer_derivation.json',dict(source=str(source),sha256=sha(source),replacements=replacements,target_decoders_changed=False))
