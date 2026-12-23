# -*- coding: utf-8 -*-
r"""Bring the results of the second workstation back into the project (run on the author's workstation).

    python import_school_results.py <results_A_....zip> [<results_B_....zip> ...] [--dry-run]

For every archive: the manifest inside the archive is checked against the archive content (SHA-256), then every file
is installed at its place under research_20261009.  A file that already exists is never overwritten: identical
content is skipped, different content stops the import.  Exception (2026-12-21): a job log (.log) whose present
content is the exact beginning of the archived one is replaced by the longer file (the second workstation appends
to the log of a job that is run again).  The hashes at arrival are appended to
arrival_log.csv, which records when each forecast file reached this workstation (before any assembling or scoring).
Nothing is scored here.
"""
import argparse
import csv
import datetime
import hashlib
import io
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('archives', nargs='+', type=Path); a.add_argument('--dry-run', action='store_true')
    x = a.parse_args()
    stamp = datetime.datetime.now().astimezone().isoformat()
    log_rows = []
    for arc in x.archives:
        with zipfile.ZipFile(arc) as z:
            manifest = list(csv.DictReader(io.StringIO(z.read('results_manifest.csv').decode('utf-8'))))
            names = set(z.namelist()); new = same = grown = 0
            for row in manifest:
                member = 'research_20261009/' + row['path']
                if member not in names:
                    sys.exit(f'{arc.name}: {row["path"]} is listed in the manifest but missing in the archive')
                data = z.read(member)
                if len(data) != int(row['bytes']) or hashlib.sha256(data).hexdigest() != row['sha256']:
                    sys.exit(f'{arc.name}: {row["path"]} is damaged (size or SHA-256 differs from the manifest)')
                dest = R / row['path']
                if dest.exists():
                    old = dest.read_bytes()
                    if hashlib.sha256(old).hexdigest() == row['sha256']:
                        same += 1; continue
                    # The second workstation appends to job logs when a job is run again (e.g. the AutoTimes jobs after
                    # the patch of 2026-12-21).  A .log file may therefore grow, but only by appending: the file already
                    # here must be the exact beginning of the new one.  Every other kind of file must be identical.
                    if not (dest.suffix == '.log' and len(data) > len(old) and data[:len(old)] == old):
                        sys.exit(f'{dest} already exists with different content; nothing more is imported')
                    grown += 1
                    if not x.dry_run:
                        tmp = dest.with_name(dest.name + '.importing')
                        with open(tmp, 'xb') as f:
                            f.write(data)
                        tmp.replace(dest)
                        log_rows.append((stamp, arc.name, row['path'], row['bytes'], row['sha256'] + ' (log extended)'))
                    continue
                new += 1
                if not x.dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with open(dest, 'xb') as f:
                        f.write(data)
                    log_rows.append((stamp, arc.name, row['path'], row['bytes'], row['sha256']))
            print(f'{arc.name}: {len(manifest)} files verified; {new} {"would be installed" if x.dry_run else "installed"}, '
                  f'{grown} log files {"would be extended" if x.dry_run else "extended"}, {same} already present and identical')
    if log_rows:
        path = HERE / 'arrival_log.csv'; first = not path.exists()
        with path.open('a', encoding='utf-8', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            if first:
                w.writerow(['arrived_at', 'archive', 'path', 'bytes', 'sha256'])
            w.writerows(log_rows)
        print('arrival hashes appended to', path)


if __name__ == '__main__':
    main()
