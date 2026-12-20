# -*- coding: utf-8 -*-
r"""Small launcher used by the .bat files (they contain no non-ASCII path).

    py -3.12 tools\launch.py mount        attach the virtual disk as F: again (after a restart of the computer)
    py -3.12 tools\launch.py A|B|C        run one task with the project environment
    py -3.12 tools\launch.py all          A, then B, then C
    py -3.12 tools\launch.py status       progress of the three tasks
    py -3.12 tools\launch.py collect      pack the results for the way back
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
R = Path('F:/chatgpt/基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測/research_20261009')
PY = R / '.venv-timeseries' / 'Scripts' / 'python.exe'


def mount():
    if R.exists():
        return True
    cfg = json.loads((TOOLS / 'school_config.json').read_text(encoding='utf-8')) if (TOOLS / 'school_config.json').exists() else {}
    if cfg.get('mode') != 'vhdx' or not cfg.get('vhdx'):
        print('The project folder on F: is missing and no virtual disk is recorded. Run 00_setup.bat first.'); return False
    if not ctypes.windll.shell32.IsUserAnAdmin():
        print('The virtual disk has to be attached again. Start this .bat with "Run as administrator".'); return False
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='ascii') as f:
        f.write(f'select vdisk file="{cfg["vhdx"]}"\nattach vdisk\n'); script = f.name
    subprocess.run(['diskpart', '/s', script]); os.unlink(script)
    if not R.exists():
        print('F: is still not available. Open Disk Management, attach', cfg['vhdx'], 'and give it the letter F:.'); return False
    return True


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what == 'mount':
        return 0 if mount() else 1
    if what not in ('A', 'B', 'C', 'all', 'status', 'collect'):
        print(__doc__); return 2
    if not mount():
        return 1
    if not PY.exists():
        print('The Python environment is missing. Run 00_setup.bat first.'); return 1
    if what == 'collect':
        return subprocess.run([str(PY), '-X', 'utf8', '-u', str(TOOLS / 'collect_results.py')]).returncode
    tasks = ['A', 'B', 'C'] if what == 'all' else [what]
    code = 0
    for t in tasks:
        r = subprocess.run([str(PY), '-X', 'utf8', '-u', str(TOOLS / 'school_runner.py'), t]).returncode
        code = code or r
        if t in ('A', 'B', 'C') and r != 0:
            print(f'Task {t} did not finish completely (see logs\\task_{t}.log).' + (' The next task is started anyway.' if what == 'all' and t != tasks[-1] else ''))
    return code


if __name__ == '__main__':
    sys.exit(main())
