"""Create an inspectable derivative of the frozen two-phase training routine."""
import ast,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import sha,need
source=ROOT.parent/'sequence_models_v2.py'
text=source.read_text(encoding='utf-8');tree=ast.parse(text)
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_predict')
body=ast.get_source_segment(text,function)
for old,new in [('0<steps<=200','0<steps<=1000'),("'budget_cap_binding':steps==200","'budget_cap_binding':steps==1000")]:
    need(body.count(old)==1,'Source structure changed');body=body.replace(old,new)
header='''"""Frozen-base training logic; only selector max budget raised to1000 steps."""
import gc,json,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from sequence_models_v2 import make_model as original_factory,fit_eligible_frame

def make_model(family, *, steps=1000, **kwargs):
    return original_factory(family,steps=steps,**kwargs)

'''
out=ROOT/'backend.py';need(not out.exists(),'Do not replace generated backend')
out.write_text(header+body+'\n',encoding='utf-8')
print('GENERATED',sha(out),flush=True)
