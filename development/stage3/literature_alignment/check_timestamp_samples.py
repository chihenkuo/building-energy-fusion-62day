"""Synthetic correctness tests only: no real data, fitting, or performance claims."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timestamp_samples import (DIRECT_FEATURES, GAN_FEATURES, align_predictions, build_features,
                               make_common_samples)


def fixture(n=1100):
    t = pd.date_range('2016-01-01', periods=n, freq='h')
    energy = pd.DataFrame({'timestamp': t, 'y': np.arange(n, dtype=float) + 1})
    weather = pd.DataFrame({'timestamp': t, 'airTemperature': 20.,
                            'dewTemperature': 10., 'windSpeed': 1.})
    return t, energy, weather


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Invalid input unexpectedly accepted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    passed = []
    t, energy, weather = fixture()
    frame = build_features(energy, weather)
    counts = {}
    for h in (1, 24, 168, 672):
        s = make_common_samples(frame, 'synthetic', h)
        assert len(s.keys) == 1100 - 168 - h
        assert ((s.keys.target_time - s.keys.issue_time) == pd.Timedelta(hours=h)).all()
        origin = ((s.keys.issue_time - t[0]) / pd.Timedelta(hours=1)).to_numpy(dtype=int)
        np.testing.assert_array_equal(s.target, origin + h + 1)
        np.testing.assert_array_equal(s.sequence[:, -1, 0], origin + 1)
        np.testing.assert_array_equal(s.sequence[:, 0, 0], origin - 166)
        np.testing.assert_array_equal(s.direct[:, DIRECT_FEATURES.index('lag_168')], origin - 167)
        assert s.keys.target_time.iloc[-1] == t[-1]
        counts[str(h)] = len(s.keys)
    passed.append('All four horizons use exact elapsed time, correct lookback, and include last eligible target')

    gan = make_common_samples(frame, 'synthetic', 24, sequence_features=GAN_FEATURES)
    assert gan.sequence.shape == (1100 - 335 - 24, 168, 13)
    assert gan.keys.issue_time.iloc[0] == t[335]
    assert gan.sequence[0, 0, GAN_FEATURES.index('lag_168')] == 1.
    assert gan.sequence[0, -1, 0] == 336.
    rejects(lambda: make_common_samples(frame, 'synthetic', 24, sequence_features=('y', 'y')))
    rejects(lambda: make_common_samples(frame, 'synthetic', 24, sequence_features=('unavailable',)))
    passed.append('GAN preserves all 13 author features and nested lag history; no silent substitution of 5-feature LSTM input')

    missing_w = weather.drop(index=220)
    missing_e = energy.drop(index=230)
    gaps = build_features(missing_e, missing_w)
    assert len(gaps) == len(frame) and pd.isna(gaps.iloc[220].airTemperature)
    assert pd.isna(gaps.iloc[230].y) and pd.isna(gaps.iloc[254].lag_24)
    s = make_common_samples(gaps, 'synthetic', 24)
    assert ((s.keys.target_time - s.keys.issue_time) == pd.Timedelta(hours=24)).all()
    assert not s.keys.issue_time.between(t[220], t[397]).any()
    assert not (s.keys.target_time == t[230]).any()
    assert s.coverage['common_pairs'] < s.coverage['direct_complete_and_target_available']
    passed.append('Missing energy and weather retain hourly grid and impose explicit common completeness mask')

    single = make_common_samples(frame, 'synthetic', 24, issue_start=t[250], target_end=t[275])
    assert len(single.keys) == 1 and single.keys.target_time.iloc[0] == t[274]
    future_e, future_w = energy.copy(), weather.copy()
    future_e.loc[251:, 'y'] += 10000
    future_w.loc[251:, 'airTemperature'] += 10000
    changed = make_common_samples(build_features(future_e, future_w), 'synthetic', 24,
                                   issue_start=t[250], target_end=t[275])
    np.testing.assert_array_equal(single.direct, changed.direct)
    np.testing.assert_array_equal(single.sequence, changed.sequence)
    np.testing.assert_array_equal(changed.target - single.target, [10000.])
    passed.append('Changing observations after issue time cannot alter either model input')

    cutoff = t[700]
    train = make_common_samples(frame, 'synthetic', 24, target_end=cutoff)
    evaluate = make_common_samples(frame, 'synthetic', 24, issue_start=cutoff, target_end=t[1000])
    assert (train.keys.target_time < cutoff).all()
    assert (evaluate.keys.issue_time >= cutoff).all()
    assert (evaluate.keys.target_time < t[1000]).all()
    assert set(train.keys.target_time).isdisjoint(set(evaluate.keys.target_time))
    passed.append('Training target cutoff and evaluation issue cutoff prevent boundary look-ahead')

    predictions = evaluate.keys.copy()
    predictions['prediction'] = evaluate.target + .1
    shuffled = predictions.sample(frac=1, random_state=42)
    np.testing.assert_array_equal(align_predictions(evaluate.keys, shuffled), evaluate.target + .1)
    for invalid in (predictions.iloc[:-1], pd.concat([predictions, predictions.iloc[:1]])):
        rejects(lambda invalid=invalid: align_predictions(evaluate.keys, invalid))
    shifted = predictions.copy()
    shifted['target_time'] += pd.Timedelta(hours=1)
    rejects(lambda: align_predictions(evaluate.keys, shifted))
    invalid = predictions.copy()
    invalid.loc[0, 'prediction'] = np.nan
    rejects(lambda: align_predictions(evaluate.keys, invalid))
    passed.append('Prediction join is permutation invariant and rejects coverage changes, duplicates, wrong times and NaNs')

    rejects(lambda: build_features(pd.concat([energy, energy.iloc[:1]]), weather))
    off_hour = energy.copy()
    off_hour.loc[0, 'timestamp'] += pd.Timedelta(minutes=1)
    rejects(lambda: build_features(off_hour, weather))
    invalid_e = energy.copy()
    invalid_e.loc[0, 'y'] = -1
    rejects(lambda: build_features(invalid_e, weather))
    rejects(lambda: make_common_samples(frame.drop(index=t[220]), 'synthetic', 24))
    for h in (0, -1, 1.5, True):
        rejects(lambda h=h: make_common_samples(frame, 'synthetic', h))
    empty = make_common_samples(frame.iloc[:100], 'synthetic', 672)
    assert empty.direct.shape == (0, 12) and empty.sequence.shape == (0, 168, 5)
    passed.append('Malformed times, duplicate readings, negative energy, invalid horizons and short-series boundaries handled')

    result = {'status': 'PASS_SYNTHETIC_TIMESTAMP_ADAPTATION_CHECKS', 'checks': passed,
              'clean_common_pair_counts': counts, 'model_fits': 0, 'real_energy_data_read': False,
              'paper_reproduction_completed': False,
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  (Path(__file__), Path(__file__).with_name('timestamp_samples.py'))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
