"""Scalar ground-truth checks for signed three-arm error decomposition."""
from pathlib import Path
import json
import sys

import audit_ablation as audit


def main():
    checks = []
    y, native, current, context = [0, 1, 2], [2, 3, 4], [1, 2, 3], [0, 1, 2]
    result = audit.decompose_sse(y, native, current, context)
    assert result["native_current37_sse"] == 12
    assert result["aligned_current37_sse"] == 3
    assert result["aligned_context67_sse"] == 0
    assert result["alignment_path_sse_reduction"] == 9
    assert result["context_path_sse_reduction"] == 3
    assert result["combined_sse_reduction"] == 12
    assert result["alignment_fraction_of_combined_reduction"] == .75
    assert result["context_fraction_of_combined_reduction"] == .25
    checks.append("Direct scalar SSE values and signed additive changes")
    result = audit.decompose_sse(y, native, [3, 4, 5], context)
    assert result["alignment_path_sse_reduction"] == -15
    assert result["context_path_sse_reduction"] == 27
    assert result["alignment_fraction_of_combined_reduction"] == -1.25
    assert result["context_fraction_of_combined_reduction"] == 2.25
    checks.append("Worsening intermediate arm retained, not clipped to positive attribution")
    result = audit.decompose_sse(y, native, current, native)
    assert result["combined_sse_reduction"] == 0
    assert result["alignment_path_sse_reduction"] == 9
    assert result["context_path_sse_reduction"] == -9
    assert result["alignment_fraction_of_combined_reduction"] is None
    assert result["context_fraction_of_combined_reduction"] is None
    checks.append("Zero net gain has undefined contribution fractions")
    for malformed in [[float("nan"), 0, 0], [0, 0]]:
        try:
            audit.decompose_sse(y, native, malformed, context)
        except AssertionError:
            pass
        else:
            raise AssertionError("Invalid vector accepted")
    checks.append("Nonfinite and shape-mismatched vectors rejected")
    helper = audit.load_helper()
    assert helper.sha(audit.CAP / "manifest.json") == audit.BASELINE_MANIFEST_SHA
    assert helper.sha(audit.STAGE3 / "extended_cap_audits/audit_v1/audit.json") == audit.BASELINE_AUDIT_SHA
    assert not any(name in sys.modules for name in ["lightgbm", "xgboost", "run_capacity_search", "run_ablation"])
    report = {"status": "PASS_SCALAR_DECOMPOSITION_AND_EXISTING_SOURCE_PINS_ONLY", "checks": checks,
              "auditor_sha256": helper.sha(Path(audit.__file__)), "helper_sha256": helper.sha(audit.HELPER),
              "real_model_fits": 0, "mock_model_fits": 0, "production_predictions_read": False,
              "energy_targets_read": False, "end_to_end_completed_output_audit": False}
    (audit.HERE / "audit_arithmetic_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
