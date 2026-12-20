# -*- coding: utf-8 -*-
r"""Bring the results of the second workstation back into the project (run on the author's workstation).

    python import_school_results.py <results_A_....zip> [<results_B_....zip> ...] [--dry-run]

For every archive: the manifest inside the archive is checked against the archive content (SHA-256), then every file
is installed at its place under research_20261009.  A file that already exists is never overwritten: identical
content is skipped, different content stops the import.  The hashes at arrival are appended to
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
            names = set(z.namelist()); new = same = 0
            for row in manifest:
                member = 'research_20261009/' + row['path']
                if member not in names:
                    sys.exit(f'{arc.name}: {row["path"]} is listed in the manifest but missing in the archive')
                data = z.read(member)
                if len(data) != int(row['bytes']) or hashlib.sha256(data).hexdigest() != row['sha256']:
                    sys.exit(f'{arc.name}: {row["path"]} is damaged (size or SHA-256 differs from the manifest)')
                dest = R / row['path']
                if dest.exists():
                    if hashlib.sha256(dest.read_bytes()).hexdigest() != row['sha256']:
                        sys.exit(f'{dest} already exists with different content; nothing more is imported')
                    same += 1; continue
                new += 1
                if not x.dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with open(dest, 'xb') as f:
                        f.write(data)
                    log_rows.append((stamp, arc.name, row['path'], row['bytes'], row['sha256']))
            print(f'{arc.name}: {len(manifest)} files verified; {new} {"would be installed" if x.dry_run else "installed"}, {same} already present and identical')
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
