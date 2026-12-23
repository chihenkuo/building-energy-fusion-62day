"""Validate calendar math and boundary failures, without any target access."""
import hashlib
import json
from datetime import timedelta, datetime
from pathlib import Path
from calendar_policy import window, schedule, permits_timestamp, calibration_windows

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    rows = schedule()
    assert len(rows) == 8
    counts = dict(windows=0, boundary_assertions=0, calibration_windows=0,
                  rejected_invalid_inputs=0, nonoverlap_pairs=0)
    for w in rows:
        ds, origin, end = w['dataset'], w['origin'], w['end_exclusive']
        assert (end-origin).total_seconds() == 1488*3600
        assert end.year == origin.year
        for role, stamp, expected in [
            ('history', origin-timedelta(hours=1), True),
            ('history', origin, False),
            ('history', end, False),
            ('forecast_truth', origin-timedelta(hours=1), False),
            ('forecast_truth', origin, True),
            ('forecast_truth', end-timedelta(hours=1), True),
            ('forecast_truth', end, False),
            ('context', origin-timedelta(hours=672), True),
            ('context', origin-timedelta(hours=673), False),
            ('context', origin, False),
        ]:
            assert permits_timestamp(ds, origin, stamp, role) == expected
            counts['boundary_assertions'] += 1
        cal = calibration_windows(ds, origin)
        assert len(cal) == 2 and cal[1]['end_exclusive'] == origin
        assert cal[0]['end_exclusive'] == origin-timedelta(days=28)
        counts['calibration_windows'] += len(cal)
        w['calibration_windows'] = cal
        counts['windows'] += 1
    for ds in ('bdg2017', 'cofactor2021'):
        a = [w for w in rows if w['dataset'] == ds]
        for prior, later in zip(a, a[1:]):
            assert prior['end_exclusive'] <= later['origin']
            counts['nonoverlap_pairs'] += 1
    for ds, origin in [('bdg2017','2016-11-01'), ('bdg2017','2017-02-01'),
                       ('cofactor2021','2020-01-01'), ('unknown','2017-01-01'),
                       ('bdg2017','2017-01-01T00:01:00'),
                       ('bdg2017','2017-01-01T00:00:00+00:00')]:
        try:
            window(ds, origin)
        except ValueError:
            counts['rejected_invalid_inputs'] += 1
        else:
            raise AssertionError('Invalid calendar input accepted')
    meta_path = RESEARCH/'independent_metadata_review_20261010/validation.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
    assert meta['status'] == 'PASS_RESERVED2017_METADATA_MATCHES_YEAR_FILTERED_TEST_GRID'
    assert meta['streams_with_incomplete_timestamp_grid'] == 0
    assert meta['building_meter_streams']*meta['hours'] == meta['metadata_rows']
    expected = meta['building_meter_streams'] * 1488
    for w in rows:
        if w['dataset'] == 'bdg2017':
            w['expected_metadata_grid_rows'] = expected
    report = dict(
        status='PASS_TARGET_FREE_CALENDAR_AND_BOUNDARY_CHECKS_NOT_FINAL_RELEASE',
        checked_at=datetime.now().astimezone().isoformat(), counts=counts,
        source_pins={str(p):digest(p) for p in [Path(__file__),ROOT/'calendar_policy.py',meta_path]},
        proposed_schedule=rows,
        expected_bdg_grid_rows_per_origin=expected,
        expected_bdg_grid_rows_all_four_origins=4*expected,
        cofactor_grid_coverage_verified=False,
        actual_target_observation_counts_verified=False,
        target_files_opened=False, model_fits=0, predictions_generated=0,
        model_roster_frozen=False, final_release_frozen=False,
        independent_accuracy_evaluated=False,
        limitations=['Calendar membership is not authorization to read targets.',
                     'The future reader must enforce these boundaries before converting numeric target fields.',
                     'Metadata completeness does not establish observed target availability.',
                     'No source clock conversion or daylight-saving policy was changed.'],
    )
    path = ROOT/'calendar_checks.json'
    with path.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2,default=str)
    print(json.dumps({k:v for k,v in report.items() if k not in ('proposed_schedule','source_pins')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    check()
