"""Independent saved-output audit of the fixed three-arm weather comparison.

Uses the existing independent capacity auditor's arithmetic, not trainer code.
No fitting, primary selection, target-dependent routing, or sealed-period IO.
"""
from pathlib import Path
import argparse
import json
import sys
import traceback

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
RESEARCH = STAGE3.parent
PREPARED = STAGE3 / "capacity_search/prepared_v1"
CAP = STAGE3 / "extended_cap_control/run_v1"
HELPER = STAGE3 / "capacity_search_output_audit/audit_capacity.py"
NAME = "full_meter_lgb_aligned_current37_cap9999"
NATIVE = "full_meter_lgb_native_cap9999"
CONTEXT = "full_meter_lgb_standard_clock_context_cap9999"
HELPER_SHA = "d57365e52285b4c965f48dfa0ce5e8b6b33cee8c3c580d9abb0537d02e462ed8"
BASELINE_MANIFEST_SHA = "0d870ab397a18a0ff485a2a8b4c8b2851f5ff808a66195476a2b3ee32175f17e"
BASELINE_AUDIT_SHA = "39700eba76d75528bceafa56be8d0094a369fd1416f529b4bc0057b8de70cc04"


def load_helper():
    import hashlib
    assert hashlib.sha256(HELPER.read_bytes()).hexdigest() == HELPER_SHA
    sys.path.insert(0, str(HELPER.parent))
    import audit_capacity
    return audit_capacity


def decompose_sse(y, native, current, context):
    """Signed additive error changes; never label these causal contributions."""
    import numpy as np
    arrays = [np.asarray(x, dtype="float64") for x in (y, native, current, context)]
    assert len({a.shape for a in arrays}) == 1 and arrays[0].ndim == 1
    assert all(np.isfinite(a).all() for a in arrays)
    yy, p0, p1, p2 = arrays
    a, b, c = (float(np.sum((yy - p) ** 2)) for p in (p0, p1, p2))
    first, second, total = a - b, b - c, a - c
    assert abs((first + second) - total) <= 1e-12 * max(1.0, a, b, c)
    return {"n": len(yy), "native_current37_sse": a, "aligned_current37_sse": b,
            "aligned_context67_sse": c, "alignment_path_sse_reduction": first,
            "context_path_sse_reduction": second, "combined_sse_reduction": total,
            "alignment_fraction_of_combined_reduction": first / total if total != 0 else None,
            "context_fraction_of_combined_reduction": second / total if total != 0 else None,
            "interpretation": "Signed error differences along the fixed three-arm path; not a factorial interaction or causal attribution"}


def perform(dest, run, release_path, release_sha, helper):
    import numpy as np
    import pandas as pd
    a = helper
    assert a.sha(release_path) == release_sha
    release = a.read(release_path)
    assert release["status"] == "ADMITTED_COMPLETED_ALIGNED37_OUTPUT_AUDIT"
    assert release["allow_prediction_read"] is True
    assert a.sha(Path(__file__)) == release["auditor_sha256"]
    assert a.sha(run / "manifest.json") == release["completed_manifest_sha256"]
    manifest = a.read(run / "manifest.json")
    assert manifest["status"] == "COMPLETED_FIXED_ABLATION_PENDING_INDEPENDENT_OUTPUT_AUDIT"
    assert manifest["completed_meters"] == [0, 1, 2, 3] and manifest["new_model_fits"] == 4
    assert manifest["model"] == NAME and manifest["features"] == 37
    assert manifest["primary_selection_eligible"] is False and manifest["source_hashes_unchanged"] is True
    snapshot = dict(manifest["source_sha256"])
    snapshot.update({str(run / k): v for k, v in manifest["artifacts_sha256"].items()})
    snapshot.update({str(Path(__file__)): release["auditor_sha256"], str(release_path): release_sha,
                     str(run / "manifest.json"): release["completed_manifest_sha256"], str(HELPER): HELPER_SHA,
                     str(CAP / "manifest.json"): BASELINE_MANIFEST_SHA})
    baseline_audit_path = STAGE3 / "extended_cap_audits/audit_v1/audit.json"
    snapshot[str(baseline_audit_path)] = BASELINE_AUDIT_SHA
    for path, digest in snapshot.items():
        assert a.sha(path) == digest, path
    baseline = a.read(CAP / "manifest.json")
    assert baseline["status"] == "completed" and baseline["source_hashes_unchanged"] is True
    assert a.read(baseline_audit_path)["status"] == "PASS_COMPLETED_OUTPUT_ARITHMETIC_AUDIT"
    assert manifest["parameters"] == baseline["parameters"] == a.read(HERE / "protocol_v1.json")["parameters"]
    assert a.sha(run / "dev_predictions.parquet") == manifest["predictions_sha256"]
    assert a.sha(CAP / "dev_predictions.parquet") == baseline["predictions_sha256"]
    snapshot[str(CAP / "dev_predictions.parquet")] = baseline["predictions_sha256"]
    raw_path = RESEARCH / "data_cache/dev_month07_08.parquet"
    assert str(raw_path) in baseline["source_sha256"], "Raw development source not pinned"
    snapshot[str(raw_path)] = baseline["source_sha256"][str(raw_path)]
    assert a.sha(raw_path) == snapshot[str(raw_path)]
    raw = pd.read_parquet(raw_path, columns=a.META + ["meter_reading"])
    y = np.log1p(raw.meter_reading.to_numpy(dtype="float32")).astype("float64")
    ids = raw.original_row_id.to_numpy()
    assert len(raw) == 3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp("2016-07-01") and raw.timestamp.max() == pd.Timestamp("2016-08-31 23:00")
    np.testing.assert_array_equal(ids, np.load(PREPARED / "dev_row_ids.npy", allow_pickle=False))
    original_early_path = RESEARCH / "experiments/meter_models_v1/early_stop_row_ids.npy"
    assert a.sha(original_early_path) == baseline["source_sha256"][str(original_early_path)]
    early_ids = np.load(original_early_path, allow_pickle=False)
    early = np.isin(ids, early_ids)
    assert early.sum() == 300000
    np.testing.assert_array_equal(ids[early], early_ids)
    np.testing.assert_array_equal(early, np.load(PREPARED / "early_mask.npy", allow_pickle=False))
    snapshot[str(original_early_path)] = a.sha(original_early_path)
    output = pd.read_parquet(run / "dev_predictions.parquet")
    reference = pd.read_parquet(CAP / "dev_predictions.parquet", columns=a.META + ["target_log", NATIVE, CONTEXT])
    assert list(output.columns) == a.META + ["target_log", NAME]
    for frame in (output, reference):
        pd.testing.assert_frame_equal(frame[a.META], raw[a.META], check_dtype=False)
        np.testing.assert_array_equal(frame.target_log.to_numpy(), y)
    values = {NATIVE: reference[NATIVE].to_numpy(dtype="float64"),
              NAME: output[NAME].to_numpy(dtype="float64"), CONTEXT: reference[CONTEXT].to_numpy(dtype="float64")}
    metrics = {name: a.scores(raw, y, pred, early) for name, pred in values.items()}
    a.compare_numbers(metrics[NAME], manifest["scores"], 2e-10)
    details = a.read(run / "meter_results.json")
    assert [r["meter"] for r in details] == [0, 1, 2, 3]
    assert sum(r["train_rows"] for r in details) == 9543337
    checks = []
    for meter, info in enumerate(details):
        assert info["model"] == NAME and info["backend"] == "lgb"
        vi = np.flatnonzero(raw.meter.to_numpy() == meter)
        local_early = np.flatnonzero(early[vi])
        np.testing.assert_array_equal(ids[vi], np.load(PREPARED / f"dev_meter{meter}_row_ids.npy", allow_pickle=False))
        np.testing.assert_array_equal(local_early, np.load(PREPARED / f"early_meter{meter}_local_positions.npy", allow_pickle=False))
        assert info["early_rows"] == len(local_early)
        assert info["train_rows"] == len(np.load(PREPARED / f"train_meter{meter}_row_ids.npy", allow_pickle=False))
        part = pd.read_parquet(run / f"dev_meter{meter}_predictions.parquet")
        pd.testing.assert_frame_equal(part[a.META].reset_index(drop=True), raw.iloc[vi][a.META].reset_index(drop=True), check_dtype=False)
        np.testing.assert_array_equal(part.target_log.to_numpy(), y[vi])
        raw_prediction = part.raw_prediction.to_numpy(dtype="float64")
        assert np.isfinite(raw_prediction).all()
        clipped = np.maximum(raw_prediction, 0).astype("float32")
        np.testing.assert_array_equal(clipped, part[NAME].to_numpy())
        np.testing.assert_array_equal(clipped, values[NAME][vi])
        a.compare_numbers(a.scores(raw.iloc[vi], y[vi], clipped, early[vi]), info["scores"], 2e-10)
        contract = a.read(run / f"meter{meter}_feature_contract.json")
        original_contract = a.read(PREPARED / f"meter{meter}_feature_contract.json")
        assert contract == {"columns": original_contract["columns"][:37], "categoricals": original_contract["categoricals"]}
        assert len(original_contract["columns"]) == 67
        model = run / f"meter{meter}.txt"
        assert a.sha(model) == info["model_sha256"]
        curve = a.read(run / f"meter{meter}_training_curve.json")
        checked = a.inspect_model(model, "lgb", info, curve, contract)
        best = checked["best_round"]
        es_score = a.rmsle(y[vi][local_early], raw_prediction[local_early])
        assert abs(curve["valid_0"]["rmsle_clipped"][best - 1] - es_score) <= 2e-10
        resolved = a.read(run / f"meter{meter}_resolved_parameters.json")
        for key, value in manifest["parameters"].items():
            mapped_key = {"n_jobs": "num_threads", "n_estimators": "num_iterations"}.get(key, key)
            assert resolved[mapped_key] == ([value] if key == "metric" else value)
        assert resolved["categorical_column"] == [0, 1, 2, 3, 36]
        checks.append({"meter": meter, **checked, "independent_ES_rmsle": es_score})
    comparisons = []
    for base, candidate, interpretation in [
        (NATIVE, NAME, "Alignment effect conditional on current-weather-only features"),
        (NAME, CONTEXT, "Trailing-weather context effect conditional on aligned weather"),
        (NATIVE, CONTEXT, "Combined weather recipe difference")]:
        p0, p1 = values[base], values[candidate]
        comparisons.append({"reference": base, "candidate": candidate, "interpretation": interpretation,
            "relative_rmsle_improvement_pct": 100 * (1 - metrics[candidate]["full"]["rmsle"] / metrics[base]["full"]["rmsle"]),
            "macro_relative_improvement_pct": 100 * (1 - metrics[candidate]["full"]["macro_building_meter_rmsle"] / metrics[base]["full"]["macro_building_meter_rmsle"]),
            "building_bootstrap": a.bootstrap(raw.building_id.to_numpy(), (y-p0)**2, (y-p1)**2, repeats=2000, seed=20261009),
            "site_bootstrap": a.bootstrap(raw.site_id.to_numpy(), (y-p0)**2, (y-p1)**2, repeats=2000, seed=20261009)})
    masks = {"all": np.ones(len(y), dtype=bool), "non_ES": ~early, "ES": early,
             "recorded_zero": y == 0, "recorded_positive": y > 0,
             "july": raw.timestamp.dt.month.to_numpy() == 7, "august": raw.timestamp.dt.month.to_numpy() == 8}
    masks.update({f"meter_{m}": raw.meter.to_numpy() == m for m in range(4)})
    strata = {key: decompose_sse(y[mask], values[NATIVE][mask], values[NAME][mask], values[CONTEXT][mask])
              for key, mask in masks.items()}
    for path, digest in snapshot.items():
        assert a.sha(path) == digest, path
    a.dump(dest / "input_snapshot.json", snapshot)
    a.dump(dest / "metrics.json", metrics)
    a.dump(dest / "paired_comparisons.json", comparisons)
    a.dump(dest / "signed_sse_path.json", strata)
    a.dump(dest / "audit.json", {"status": "PASS_COMPLETED_FIXED_ALIGNED37_OUTPUT_AUDIT", "rows": len(y),
           "model_checks": checks, "independent_arithmetic": True, "real_model_fits": 0,
           "sealed_energy_labels_read": False, "primary_selection_eligible": False,
           "limitations": ["One seed, exposed development and reused early stopping, descriptive unadjusted intervals",
                           "Three-arm path lacks native-context67 arm; no clock-by-context interaction estimate",
                           "Feature count changes can also change feature subsampling under a fixed seed",
                           "Serialization replay was performed by the training runner; this audit checks saved model structure and arithmetic",
                           "No novelty, independent generalization, or literature-superiority conclusion"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--release-sha256", required=True)
    args = parser.parse_args()
    helper = load_helper()
    run = HERE / helper.local_tag(args.run_tag)
    dest = HERE / helper.local_tag(args.tag)
    dest.mkdir(exist_ok=False)
    try:
        perform(dest, run, Path(args.release).resolve(), args.release_sha256, helper)
    except Exception as error:
        helper.dump(dest / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
