"""Exercise actual admission failures without reading targets or fitting models."""
from pathlib import Path
import json
import sys
import tempfile

import run_ablation as runner


def rejected(path, checksum, message):
    try:
        runner.check_release(path, checksum)
    except ValueError as error:
        if message not in str(error):
            raise AssertionError(str(error)) from error
        return message
    raise AssertionError("Unsafe admission unexpectedly accepted")


def main():
    results = []
    actual_release = runner.SEARCH / "root_fit_release_v1.json"
    results.append(rejected(actual_release, "0" * 64, "Release checksum differs"))
    results.append(rejected(actual_release, runner.sha(actual_release), "Not an ablation fit release"))
    # Construct only small admission metadata in an automatically cleaned temp
    # folder. The fixture is never passed to main()/fit() and has no data paths.
    source_paths = [Path(runner.__file__), runner.HERE / "project_features.py", runner.HERE / "protocol_v1.json",
                    runner.SEARCH / "run_capacity_search.py", runner.SEARCH / "protocol.json"]
    fixture = {"status": "ADMITTED_FIXED_ALIGNED_CURRENT37_ABLATION", "allow_model_fit": True,
               "prior_fit_lanes_released": False, "capacity_process_exit_code": 0,
               "allow_primary_selection": False,
               "source_sha256": {str(p.resolve()): runner.sha(p) for p in source_paths},
               "capacity_manifest_sha256": runner.sha(runner.SEARCH_RUN / "manifest.json")}
    with tempfile.TemporaryDirectory(prefix="aligned37_guard_") as directory:
        path = Path(directory) / "fixture.json"

        def check(message):
            path.write_text(json.dumps(fixture), encoding="utf-8")
            results.append(rejected(path, runner.sha(path), message))

        check("Single fit lane has not been released")
        fixture["prior_fit_lanes_released"] = True
        fixture["capacity_process_exit_code"] = 1
        check("Capacity process did not finish successfully")
        fixture["capacity_process_exit_code"] = 0
        fixture["allow_primary_selection"] = True
        check("Ablation cannot enter primary selection")
        fixture["allow_primary_selection"] = False
        actual_status = runner.read(runner.SEARCH_RUN / "manifest.json")["status"]
        if actual_status != "completed":
            check("Capacity queue is incomplete")
    assert not any(name in sys.modules for name in ["lightgbm", "xgboost", "pandas", "numpy"])
    record = {"status": "PASS_ADMISSION_FAILURE_PATHS_ONLY", "rejections_checked": results,
              "capacity_status_at_check": actual_status, "real_model_fits": 0, "mock_model_fits": 0,
              "energy_target_rows_read": 0, "backend_imports": 0,
              "successful_admission_exercised": False, "end_to_end_fit_exercised": False,
              "runner_sha256": runner.sha(Path(runner.__file__))}
    (runner.HERE / "runner_guard_checks.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
