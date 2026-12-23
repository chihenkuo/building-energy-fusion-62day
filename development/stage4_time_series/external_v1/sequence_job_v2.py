import sys,runpy
from pathlib import Path
parent=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(parent))
runpy.run_path(str(parent/'sequence_job_v2.py'),run_name='__main__')
