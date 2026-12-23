# Preview of the reproduction check on the 98 returned jobs; writes only into the scratchpad folder given as argv[1].
import sys, os
from pathlib import Path
T24 = Path(r'F:/chatgpt/基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測/research_20261009/enb_revision_r1/T2_4_deep_models')
sys.path.insert(0, str(T24)); os.chdir(T24)
import t24_common as C
import check_reproduction as CR
runs = str(C.HERE / 'runs')
C.HERE = Path(sys.argv[1])            # redirect reproduction_checks/ to the scratchpad
sys.exit(CR.main(['--root', runs, '--save']))
