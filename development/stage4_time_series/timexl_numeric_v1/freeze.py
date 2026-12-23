import sys,datetime,py_compile,inspect
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from models import FAMILIES,AUTHOR,TimeXLNumericForecast
from neuralforecast.common._base_model import BaseModel
import neuralforecast.core as nf_core
checks=read(ROOT/'backend_checks.json')
need(checks['status']=='PASS_TWO_NUMERIC_COMPONENTS_FULL_HORIZON_TRAIN_RELOAD','Missing backend checks');verify(checks['source_pins'])
main=read(HERE/'release_v2.json');external=read(HERE/'external_v1/release_v1.json')
pins={**main['pins'],**external['pins']}
paths=list(ROOT.glob('*.py'))+[ROOT/'backend_checks.json',ROOT/'pipeline_derivation.json',AUTHOR,
    HERE/'release_v2.json',HERE/'external_v1/release_v1.json',Path(inspect.getfile(BaseModel)),Path(nf_core.__file__)]
for p in paths:pins[str(p.resolve())]=sha(p)
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
jobs=[]
for dataset,origins,meters in [('main',['2016-07-01','2016-06-01','2016-08-01'],range(4)),('external',['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],range(3))]:
    for origin in origins:
        for family in FAMILIES:
            for meter in meters:jobs.append(dict(dataset=dataset,origin=origin,family=family,meter=meter))
need(len(jobs)==48,'Wrong roster');verify(pins)
write(ROOT/'release_v1.json',dict(status='FROZEN48_TIMEXL_NUMERIC_COMPONENT_JOBS',pins=pins,
    package_versions=main['package_versions'],created_at=datetime.datetime.now().astimezone().isoformat(),
    families=FAMILIES,jobs=jobs,wall_seconds_per_job=7200,real_model_fits_planned=96,
    context_hours=CONTEXT,horizon_hours=HORIZON,selector_budget_steps=200,random_seed=20261009,
    device='cpu',threads=2,full_TimeXL_reproduction=False,text_used=False,LLM_used=False,
    primary_source='https://arxiv.org/html/2503.01013v3#A7',
    recipe='Two matched numerical components; author convolutions with or without learned prototype reconstruction. 24-bin temporal pooling; positive linear head; masked MSE. No auxiliary classification, prototype regularization, evidence projection or text/LLM.',
    distinctions=['This tests a restricted numerical adaptation, not the complete author regression implementation or reported TimeXL accuracy.',
      'Gaussian similarity normalization, pooling and positive-weight parameterization are implementation choices; Appendix G is insufficient to establish exact parity.',
      'No class labels are fabricated from regression targets. Prototypes are not constrained to retrieved training examples; case-based explanation faithfulness is unproven.',
      'Historical weather only; actual future weather is not consumed. Existing tree/foundation comparisons have different information sets.',
      'Two numerical arms have matched convolution, pooling and head; prototype arm adds1280 learned parameters.',
      'Single seed and200 selector steps; accuracy, convergence and cross-dataset gains remain unmeasured.'],
    evaluation='All48 jobs complete before scoring. Three main origins, four CU-BEMS origins; unchanged fixed LGB127 fallback and unchanged target decoders.',
    final_test_read=False,novelty_claim=False,primary_promoted=False))
print('FROZEN',sha(ROOT/'release_v1.json'),flush=True)
