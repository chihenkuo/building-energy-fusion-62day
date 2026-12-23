"""Explicit, checked adaptation of the existing independent scoring routine."""
from experiment import *
source=(PARENT/'score_gate.py').read_text(encoding='utf8')
changes=[
    ('Score all84 forecasts only after the nested calibration pipeline completes.', 'Score all28 two-expert forecasts only after every forecast completes.'),
    ('from gate import ARMS', 'from experiment import ARMS'),
    ("ROOT/'gate_release_v1.json'", "ROOT/'release.json'"),
    ("ROOT/'gate_prediction_completion_v1.json'", "ROOT/'prediction_completion.json'"),
    ("'COMPLETE84_LEARNED_MIXTURE_FORECASTS'", "'COMPLETE28_TWO_EXPERT_FORECASTS'"),
    ("len(done['predictions'])==84", "len(done['predictions'])==28"),
    ("for arm in ['half_control','equal3_chronos','equal4']:", "for arm in ['half_control']:"),
    ("for arm in ARMS[3:]:", "for arm in ARMS[1:]:"),
    ("refs=['equal3_chronos','equal4']", "refs=['half_control']"),
    ("elif arm=='conditional3':refs+=['global3','generic3']", "elif arm=='conditional2':refs+=['global2','generic2']"),
    ("'COMPLETE84_NESTED_LEARNED_MIXTURE_COMPARISON'", "'COMPLETE28_TWO_EXPERT_ABLATION_COMPARISON'"),
    ("'all84_forecasts_before_new_scoring':True,'gate_fits':63", "'all28_forecasts_before_new_scoring':True,'gate_fits':21"),
]
for before,after in changes:
    need(source.count(before)==1, 'Ambiguous source adaptation: '+before)
    source=source.replace(before,after)
path=ROOT/'score.py'
with path.open('x',encoding='utf8') as f: f.write(source)
write(ROOT/'scorer_derivation.json',dict(parent_path=str(PARENT/'score_gate.py'),parent_sha256=sha(PARENT/'score_gate.py'),output_sha256=sha(path),replacements=changes))

