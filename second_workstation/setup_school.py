# -*- coding: utf-8 -*-
r"""One-time setup of the ENB-D-26-09157 task package on a second Windows workstation.

    py -3.12 tools\setup_school.py [--vhd-dir D:\ENB_F] [--vhd-gb 160] [--skip-extract] [--skip-env] [--skip-checks]

What it does, in this order:
  1. makes sure a REAL drive F: exists.  The frozen experiment code checks its own files by absolute path
     (F:\chatgpt\...\research_20261009\...), and a SUBST mapping is not enough because Python resolves it to the
     underlying folder.  If the computer already has a drive F:, it is used.  Otherwise a virtual disk file
     (ENB_F.vhdx, grows as needed) is created in --vhd-dir and attached as F: (needs an administrator console);
  2. extracts payload_*.zip of the task folder into F:\ and checks every file against tools\payload_manifest.csv;
  3. creates the Python environment F:\...\research_20261009\.venv-timeseries with the pinned package versions
     (needs internet: PyPI and download.pytorch.org);
  4. checks the GPU, runs the pin check of the deep-model package and one two-step CPU test job.
The script can be run again: finished steps are skipped.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
TOOLS = TASK / 'tools'
REL = 'chatgpt/基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測/research_20261009'
R = Path('F:/') / REL
VENV = R / '.venv-timeseries'
PY = VENV / 'Scripts' / 'python.exe'
CONFIG = TOOLS / 'school_config.json'


def say(*a):
    print(*a, flush=True)


def stop(msg):
    say('\n[STOP] ' + msg); sys.exit(1)


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                                    # noqa: BLE001
        return False


def drive_type(letter='F'):
    # 0 unknown, 1 no such root, 2 removable, 3 fixed, 4 network, 5 CD-ROM, 6 RAM disk
    return ctypes.windll.kernel32.GetDriveTypeW(f'{letter}:\\')


def is_subst(letter='F'):
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.QueryDosDeviceW(f'{letter}:', buf, 1024)
    return n > 0 and buf.value.startswith('\\??\\')


def diskpart(lines):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='ascii') as f:
        f.write('\n'.join(lines) + '\n'); path = f.name
    r = subprocess.run(['diskpart', '/s', path], capture_output=True, text=True, errors='replace')
    os.unlink(path)
    say(r.stdout.strip()[-1500:])
    return r.returncode


def ensure_drive(args):
    t = drive_type()
    if t != 1:
        if is_subst():
            stop('F: is a SUBST mapping. Remove it (subst F: /D) and run this setup again: a real drive is required.')
        if t in (4, 5):
            stop('F: is a network or optical drive on this computer. Please free the letter F: (Disk Management or the '
                 'drive mapping) and run the setup again, or ask for a package adapted to another letter.')
        say(f'[1] drive F: exists (type {t}); it is used as it is.')
        if not CONFIG.exists():                          # a second run after the virtual disk was created keeps its record
            CONFIG.write_text(json.dumps({'mode': 'existing_drive', 'vhdx': None}, indent=1), encoding='utf-8')
        free = shutil.disk_usage('F:/').free / 2 ** 30
        if free < 90:
            say(f'[warning] only {free:.0f} GB free on F:; the three tasks need about 90 GB (data, environment, results).')
        return
    if not is_admin():
        stop('This computer has no drive F:. A virtual disk has to be created and attached as F:, which needs '
             'administrator rights.\n       Right-click 00_setup.bat and choose "Run as administrator".')
    vdir = Path(args.vhd_dir)
    try:
        str(vdir).encode('ascii')
    except UnicodeEncodeError:
        stop('--vhd-dir must be a path with plain ASCII characters, for example D:\\ENB_F')
    vdir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(vdir).free / 2 ** 30
    if free < 90:
        say(f'[warning] only {free:.0f} GB free on the drive of {vdir}; the three tasks need about 90 GB (data, environment, results).')
    vhdx = vdir / 'ENB_F.vhdx'
    if vhdx.exists():
        say(f'[1] attaching the existing virtual disk {vhdx} as F:')
        diskpart([f'select vdisk file="{vhdx}"', 'attach vdisk'])
        if drive_type() == 1:
            diskpart([f'select vdisk file="{vhdx}"', 'select partition 1', 'assign letter=F'])
    else:
        say(f'[1] creating the virtual disk {vhdx} (up to {args.vhd_gb} GB, grows as needed) and attaching it as F:')
        code = diskpart([f'create vdisk file="{vhdx}" maximum={args.vhd_gb * 1024} type=expandable', f'select vdisk file="{vhdx}"', 'attach vdisk',
                         'create partition primary', 'format fs=ntfs label="ENB_F" quick', 'assign letter=F'])
        if code != 0:
            stop('diskpart could not create the virtual disk (see the messages above).')
    if drive_type() == 1:
        stop('F: is still missing after diskpart. Open Disk Management, attach ' + str(vhdx) + ' and give it the letter F:.')
    CONFIG.write_text(json.dumps({'mode': 'vhdx', 'vhdx': str(vhdx)}, indent=1), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def extract():
    zips = sorted(TASK.glob('payload_*.zip'))
    if not zips:
        stop('No payload_*.zip next to this setup. Download the whole task folder first.')
    free = shutil.disk_usage('F:/').free / 2 ** 30
    say(f'[2] extracting {len(zips)} archives into F:\\ ({free:.0f} GB free on F:)')
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            members = zf.infolist(); n = 0
            for m in members:
                target = Path('F:/') / m.filename
                if m.is_dir():
                    continue
                if target.exists() and target.stat().st_size == m.file_size:
                    continue
                zf.extract(m, 'F:/'); n += 1
            say(f'    {z.name}: {len(members)} entries, {n} written')


def verify():
    manifest = TOOLS / 'payload_manifest.csv'
    with manifest.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    say(f'[2] checking {len(rows)} files against the manifest (a few minutes)')
    bad = []
    for k, r in enumerate(rows, 1):
        p = Path('F:/') / r['path']
        if not p.exists():
            bad.append(('missing', r['path']))
        elif p.stat().st_size != int(r['bytes']) or sha256(p) != r['sha256']:
            bad.append(('changed', r['path']))
        if k % 2000 == 0:
            say(f'    {k} of {len(rows)}')
    if bad:
        for kind, path in bad[:20]:
            say('   ', kind, path)
        stop(f'{len(bad)} files are missing or damaged. Download the archives again and repeat the setup.')
    say('    all files are complete and unchanged')


def environment():
    if sys.version_info[:2] != (3, 12):
        stop(f'This setup must be started with Python 3.12 (found {sys.version.split()[0]}). Install Python 3.12 from python.org and use: py -3.12')
    if not PY.exists():
        say('[3] creating the Python environment', VENV)
        subprocess.run([sys.executable, '-m', 'venv', str(VENV)], check=True)
    say('[3] installing the pinned packages (several GB are downloaded; this can take 10 to 30 minutes)')
    subprocess.run([str(PY), '-m', 'pip', 'install', '--upgrade', 'pip'], check=False)
    r = subprocess.run([str(PY), '-m', 'pip', 'install', '-r', str(TOOLS / 'requirements_frozen.txt')])
    if r.returncode != 0:
        stop('pip could not install the pinned packages (see the messages above).')


def checks():
    say('[4] GPU and package check')
    code = ('import torch, json; ok = torch.cuda.is_available(); '
            'free, total = torch.cuda.mem_get_info() if ok else (0, 0); '
            'print(json.dumps({"torch": torch.__version__, "cuda": ok, "gpu": torch.cuda.get_device_name(0) if ok else None, '
            '"free_gib": round(free / 2 ** 30, 1), "total_gib": round(total / 2 ** 30, 1)}))')
    r = subprocess.run([str(PY), '-c', code], capture_output=True, text=True)
    say('   ', r.stdout.strip() or r.stderr.strip()[-800:])
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:                                    # noqa: BLE001
        stop('torch could not be imported in the new environment.')
    if not info['cuda']:
        stop('torch does not see a CUDA GPU. Update the NVIDIA driver (version 570 or newer for CUDA 12.8) and run the setup again.')
    if info['free_gib'] < 12:
        say('[warning] less than 12 GiB of GPU memory are free now; tasks A and B refuse to start below that (close other GPU programs).')
    t24 = R / 'enb_revision_r1' / 'T2_4_deep_models'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1')
    say('[4] pin check of the deep-model package (CPU)')
    r = subprocess.run([str(PY), '-X', 'utf8', '-u', 'preflight.py', '--plan', 'queue_plan.csv'], cwd=str(t24), env=env, capture_output=True, text=True, errors='replace')
    say('   ', (r.stdout.strip().splitlines() or ['(no output)'])[-1])
    if r.returncode != 0:
        say(r.stdout[-3000:]); say(r.stderr[-3000:]); stop('The pin check failed: the files on F: are not identical to the originals.')
    probe = t24 / 'smoke' / 'school_check'
    already = probe.exists() and any(probe.rglob('result.json'))
    if probe.exists() and not already:                   # an interrupted earlier test: remove it, it is only a plumbing test
        shutil.rmtree(probe)
    if not already:
        say('[4] one two-step CPU test job (DLinear), about one to three minutes')
        r = subprocess.run([str(PY), '-X', 'utf8', '-u', 'run_deep.py', '--family', 'DLinear', '--dataset', 'main', '--origin', '2016-07-01', '--meter', '3',
                            '--seed', '20261010', '--smoke', '--out-root', 'smoke/school_check'], cwd=str(t24), env=env, capture_output=True, text=True, errors='replace')
        if r.returncode != 0:
            say(r.stdout[-3000:]); say(r.stderr[-3000:]); stop('The CPU test job failed. Send this output back before starting the tasks.')
    say('    the test job ran through')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--vhd-dir', default=str(Path(os.environ.get('SystemDrive', 'C:') + '\\') / 'ENB_F'))
    a.add_argument('--vhd-gb', type=int, default=160)
    a.add_argument('--skip-extract', action='store_true'); a.add_argument('--skip-env', action='store_true'); a.add_argument('--skip-checks', action='store_true')
    x = a.parse_args()
    ensure_drive(x)
    if not x.skip_extract:
        extract(); verify()
    if not x.skip_env:
        environment()
    if not x.skip_checks:
        checks()
    say('\nSETUP_OK. Next: 01_run_A.bat, 02_run_B.bat, 03_run_C.bat (or run_all.bat); afterwards 04_collect_results.bat.')


if __name__ == '__main__':
    main()
