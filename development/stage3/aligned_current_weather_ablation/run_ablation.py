"""One fixed aligned-current-weather control; never a search candidate.

The default/help/import paths do not read energy targets or import a backend.
Execution requires a byte-pinned release after the capacity queue is audited.
"""
from pathlib import Path
import argparse
import contextlib
import gc
import hashlib
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
SEARCH = STAGE3 / "capacity_search"
PREPARED = SEARCH / "prepared_v1"
SEARCH_RUN = SEARCH / "run_v1"
TRAINER_SHA = "4354ad0a5e0f7584f90e904799d65cb3c7af222210a610c0566e0e9f797b7529"
SEARCH_PROTOCOL_SHA = "7971c72ec81bb656e1618b373d7f3d384651a4c58f4029a017a123e1c6490e9b"
PREPARED_SHA = "07d666aabda86ab7eda1f7d13dec91d24b8731b3a1ed97841ba62dd8ab27f077"
NAME = "full_meter_lgb_aligned_current37_cap9999"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_release(path, expected_sha):
    """Check admissions and small provenance files before any model/data IO."""
    require(sha(path) == expected_sha, "Release checksum differs")
    release = read(path)
    require(release["status"] == "ADMITTED_FIXED_ALIGNED_CURRENT37_ABLATION", "Not an ablation fit release")
    require(release["allow_model_fit"] is True and release["prior_fit_lanes_released"] is True,
            "Single fit lane has not been released")
    require(release["capacity_process_exit_code"] == 0, "Capacity process did not finish successfully")
    require(release["allow_primary_selection"] is False, "Ablation cannot enter primary selection")
    required = [Path(__file__), HERE / "project_features.py", HERE / "protocol_v1.json",
                SEARCH / "run_capacity_search.py", SEARCH / "protocol.json"]
    for source in required:
        require(release["source_sha256"].get(str(source.resolve())) == sha(source), "Source was not frozen: " + str(source))
    require(sha(SEARCH / "run_capacity_search.py") == TRAINER_SHA, "Shared trainer changed")
    require(sha(SEARCH / "protocol.json") == SEARCH_PROTOCOL_SHA, "Shared training protocol changed")
    require(sha(PREPARED / "manifest.json") == PREPARED_SHA, "Prepared manifest differs")
    require(sha(SEARCH_RUN / "manifest.json") == release["capacity_manifest_sha256"], "Capacity manifest differs")
    completed = read(SEARCH_RUN / "manifest.json")
    cfg = read(SEARCH / "protocol.json")
    require(completed["status"] == "completed" and completed["source_hashes_unchanged"] is True,
            "Capacity queue is incomplete")
    require(set(completed["completed_families"]) == {cfg["anchor"], *(c["name"] for c in cfg["candidates"])},
            "Capacity families are incomplete")
    require({tuple(x) for x in completed["new_completed_boosters"]} ==
            {(c["name"], m) for c in cfg["candidates"] for m in range(4)}, "Capacity boosters are incomplete")
    audit_path = Path(release["capacity_audit_path"]).resolve()
    require(audit_path.parent.parent == (STAGE3 / "capacity_search_output_audit").resolve(), "Wrong audit source")
    require(sha(audit_path) == release["capacity_audit_sha256"], "Capacity audit differs")
    audit = read(audit_path)
    require(audit["status"] == "PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT", "Capacity output audit did not pass")
    snapshot = audit_path.parent / "input_snapshot.json"
    require(sha(snapshot) == audit["input_snapshot_sha256"], "Audit snapshot differs")
    require(read(snapshot).get(str((SEARCH_RUN / "manifest.json").resolve())) == sha(SEARCH_RUN / "manifest.json"),
            "Audit is not bound to this completed capacity run")
    protocol = read(HERE / "protocol_v1.json")
    require(protocol["candidate"] == NAME and protocol["parameters"] == cfg["lgb_parameters"], "Ablation settings changed")
    require(protocol["early_stopping_rounds"] == cfg["early_stopping_rounds"] == 60, "Early stopping changed")
    require(protocol["features"] == 37 and protocol["removed_history_features"] == 30, "Feature intervention changed")
    require(protocol["source_prepared_manifest_sha256"] == PREPARED_SHA, "Protocol prepared source differs")
    return release, cfg


def fit(dest, release_path, release, cfg):
    # Importing the shared trainer here pins the same actual fit and scoring
    # implementation. Its own code_sources includes its transitive dependencies.
    sys.path.insert(0, str(SEARCH))
    import run_capacity_search as engine
    import numpy as np
    import pandas as pd
    from project_features import read_projected

    require(all(release["source_sha256"].get(k) == v for k, v in engine.code_sources().items()),
            "Shared trainer dependency was not frozen")
    pm = read(PREPARED / "manifest.json")
    require(pm["status"] == "completed_preparation", "Preparation is incomplete")
    frozen = dict(release["source_sha256"])
    frozen.update({str(PREPARED / k): v for k, v in pm["artifacts_sha256"].items()})
    frozen.update({str(Path(release_path).resolve()): sha(release_path), str(PREPARED / "manifest.json"): PREPARED_SHA,
                   str(SEARCH_RUN / "manifest.json"): release["capacity_manifest_sha256"],
                   str(Path(release["capacity_audit_path"]).resolve()): release["capacity_audit_sha256"]})
    engine.verify_hashes(frozen)
    versions = engine.verify_versions()
    engine.dump(dest / "freeze_before_fit.json", frozen)
    rows = pd.read_parquet(PREPARED / "dev_rows.parquet")
    ids = np.load(PREPARED / "dev_row_ids.npy", allow_pickle=False)
    early = np.load(PREPARED / "early_mask.npy", allow_pickle=False)
    require(len(rows) == 3460272 and early.dtype == np.bool_ and early.sum() == 300000, "DEV partition differs")
    np.testing.assert_array_equal(rows.original_row_id.to_numpy(), ids)
    np.testing.assert_array_equal(ids[early], np.load(PREPARED / "early_stop_row_ids.npy", allow_pickle=False))
    np.testing.assert_array_equal(ids[~early], np.load(PREPARED / "selection_row_ids.npy", allow_pickle=False))
    manifest = {"status": "running", "model": NAME, "scope": "fixed feature ablation on exposed development",
                "features": 37, "completed_meters": [], "new_model_fits": 0, "primary_selection_eligible": False,
                "versions": versions, "parameters": cfg["lgb_parameters"], "source_sha256": frozen,
                "sealed_energy_labels_read": False}
    engine.dump(dest / "manifest.json", manifest)
    candidate = {"name": NAME, "backend": "lgb", "capacity": 127}
    prediction = np.full(len(rows), np.nan, dtype="float32")
    details = []
    queue_started = time.perf_counter()
    for meter in range(4):
        engine.verify_hashes(frozen)
        tx = read_projected(PREPARED / f"train_meter{meter}_features.parquet", PREPARED / f"train_meter{meter}_features.schema.json")
        vx = read_projected(PREPARED / f"dev_meter{meter}_features.parquet", PREPARED / f"dev_meter{meter}_features.schema.json")
        y = np.load(PREPARED / f"train_meter{meter}_target_log.npy", allow_pickle=False)
        train_ids = np.load(PREPARED / f"train_meter{meter}_row_ids.npy", allow_pickle=False)
        vi = np.flatnonzero(rows.meter.to_numpy() == meter)
        require(len(tx) == len(y) == len(train_ids) == pm["meters"][meter]["train_rows"], "Train partition differs")
        require(len(vx) == len(vi) == pm["meters"][meter]["dev_rows"], "DEV meter partition differs")
        require(np.isfinite(y).all() and (y >= 0).all(), "Invalid training targets")
        np.testing.assert_array_equal(ids[vi], np.load(PREPARED / f"dev_meter{meter}_row_ids.npy", allow_pickle=False))
        local_early = np.load(PREPARED / f"early_meter{meter}_local_positions.npy", allow_pickle=False)
        np.testing.assert_array_equal(local_early, np.flatnonzero(early[vi]))
        np.testing.assert_array_equal(ids[vi][local_early], np.load(PREPARED / f"early_meter{meter}_row_ids.npy", allow_pickle=False))
        contract = engine.feature_contract(tx)
        engine.validate_contract(vx, contract)
        engine.dump(dest / f"meter{meter}_feature_contract.json", contract)
        engine.log(f"FIXED ABLATION meter{meter}: train={len(y):,}, dev={len(vi):,}, features=37, CPU2")
        raw, info = engine.train_one(candidate, tx, y, vx, rows.target_log.to_numpy()[vi], local_early,
                                     contract, cfg, dest, meter, queue_started, queue_started)
        prediction[vi] = np.maximum(raw, 0).astype("float32")
        part = rows.iloc[vi].copy()
        part["raw_prediction"] = raw
        part[NAME] = prediction[vi]
        part.to_parquet(dest / f"dev_meter{meter}_predictions.parquet", index=False)
        info["scores"] = engine.scored(part, prediction[vi], early[vi])
        details.append(info)
        engine.dump(dest / "meter_results.json", details)
        manifest["completed_meters"].append(meter)
        manifest["new_model_fits"] += 1
        engine.dump(dest / "manifest.json", manifest)
        del tx, vx, y, train_ids, raw, part
        gc.collect()
    require(np.isfinite(prediction).all() and sum(r["train_rows"] for r in details) == 9543337, "Incomplete pooled run")
    rows[NAME] = prediction
    rows.to_parquet(dest / "dev_predictions.parquet", index=False)
    engine.verify_hashes(frozen)
    manifest.update(status="COMPLETED_FIXED_ABLATION_PENDING_INDEPENDENT_OUTPUT_AUDIT",
                    source_hashes_unchanged=True, scores=engine.scored(rows, prediction, early),
                    predictions_sha256=sha(dest / "dev_predictions.parquet"),
                    elapsed_seconds=time.perf_counter() - queue_started,
                    artifacts_sha256={p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ("manifest.json", "run.log")})
    engine.dump(dest / "manifest.json", manifest)
    engine.log("COMPLETE fixed ablation; independent output audit remains required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    require(args.tag and Path(args.tag).name == args.tag and args.tag not in (".", "..") and
            all(c.isalnum() or c in "_-" for c in args.tag), "Use a new local output tag")
    release, cfg = check_release(args.release, args.release_sha256)
    dest = HERE / args.tag
    dest.mkdir(exist_ok=False)
    sys.path.insert(0, str(SEARCH))
    import run_capacity_search as engine
    with (dest / "run.log").open("x", encoding="utf-8") as stream:
        with contextlib.redirect_stdout(engine.Tee(sys.stdout, stream)), contextlib.redirect_stderr(engine.Tee(sys.stderr, stream)):
            try:
                fit(dest, args.release, release, cfg)
            except Exception as error:
                engine.dump(dest / "failure.json", {"error": repr(error), "traceback": traceback.format_exc(),
                            "complete": False, "automatic_resume": False})
                raise


if __name__ == "__main__":
    main()
