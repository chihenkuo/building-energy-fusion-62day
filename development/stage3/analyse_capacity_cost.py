"""Summarize recorded execution cost and actual saved-model storage, no fits."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "capacity_cost_analysis_v1"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    assert not OUT.exists()
    audit_dir = ROOT / "capacity_search_output_audit/audit_v1"
    audit = read(audit_dir / "audit.json")
    assert audit["status"] == "PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT"
    assert sha(audit_dir / "audit.json") == "367355755fc75c4bb11f0648ef1264c3b5e55834aeba892e5a53b3006dc00488"
    snapshot = read(audit_dir / "input_snapshot.json")
    evidence = {}
    def pin(path):
        actual = sha(path)
        if str(path) in snapshot:
            assert actual == snapshot[str(path)], path
        evidence[str(path)] = actual
    score_path = audit_dir / "metrics.csv"
    pin(score_path)
    with score_path.open(encoding="utf8", newline="") as stream:
        scores = {row["model"]: float(row["rmsle"]) for row in csv.DictReader(stream)}
    systems = []
    def add(name, records, models, timing_scope):
        assert sorted(r["meter"] for r in records) == [0, 1, 2, 3]
        for record, path in zip(records, models):
            pin(path)
            assert evidence[str(path)] == record["model_sha256"]
        systems.append({"model": name, "rmsle": scores[name], "boosters": 4,
                        "saved_bytes": sum(p.stat().st_size for p in models),
                        "recorded_training_seconds": sum(r["train_seconds"] for r in records),
                        "recorded_prediction_seconds": sum(r["prediction_seconds"] for r in records),
                        "best_rounds_sum": sum(r.get("best_iteration_one_based", r.get("best_iteration")) for r in records),
                        "timing_scope": timing_scope})
    for name in ["full_clock_lgb63", "full_clock_lgb255", "full_clock_xgb6", "full_clock_xgb8", "full_clock_xgb10"]:
        folder = ROOT / "capacity_search/run_v1" / name
        path = folder / "meter_results.json"
        pin(path)
        records = sorted(read(path), key=lambda r: r["meter"])
        suffix = "txt" if "lgb" in name else "json"
        add(name, records, [folder / f"meter{i}.{suffix}" for i in range(4)], "capacity_runner_recorded_intervals")
    old_path = ROOT / "full_data_v1/meter_results.json"
    extension_path = ROOT / "extended_cap_control/run_v1/meter_results.json"
    pin(old_path); pin(extension_path)
    anchor = "full_meter_lgb_standard_clock_context_cap9999"
    original = anchor.removesuffix("_cap9999")
    records = sorted([r for r in read(old_path) if r["family"] == original and r["meter"] != 1] +
                     [r for r in read(extension_path) if r["family"] == anchor], key=lambda r: r["meter"])
    paths = [ROOT / "extended_cap_control/run_v1" / f"{anchor}_meter1.txt" if i == 1 else
             ROOT / "full_data_v1" / f"{original}_meter{i}.txt" for i in range(4)]
    add(anchor, records, paths, "sum_of_original_three_fits_and_extended_meter1_fit_not_one_fresh_run")
    members = [r for r in systems if r["model"] in ["full_clock_lgb255", "full_clock_xgb10"]]
    assert len(members) == 2
    blend = {"model": "fixed_half_lgb_xgb_family_winners", "rmsle": scores["fixed_half_lgb_xgb_family_winners"],
             "timing_scope": "sum_of_component_recorded_intervals_excludes_blend_overhead_not_benchmarked_deployment"}
    for key in ["boosters", "saved_bytes", "recorded_training_seconds", "recorded_prediction_seconds", "best_rounds_sum"]:
        blend[key] = sum(r[key] for r in members)
    systems.append(blend)
    for row in systems:
        row["saved_MiB"] = row["saved_bytes"] / 1024 ** 2
    queue_path = ROOT / "capacity_search/run_v1/manifest.json"
    pin(queue_path)
    report = {"status": "DESCRIPTIVE_COMPLETED_RUN_COST_ACCOUNTING_NOT_CONTROLLED_SPEED_BENCHMARK", "systems": systems,
              "new_capacity_queue_seconds": read(queue_path)["end_to_end_fit_queue_seconds"],
              "limitations": [
                  "Training timers differ: the capacity runner includes serialization/reload checks and XGBoost matrix construction; anchor timers mainly cover fitting. Ratios are not controlled training-speed comparisons.",
                  "Prediction timers differ and may include matrix conversion, checking and artifact writes. No latency or throughput claim is supported.",
                  "Saved sizes use native LightGBM text and XGBoost JSON formats; storage is not a common parameter-count or memory benchmark.",
                  "Process peak working set is cumulative within a sequential queue, so it is deliberately not attributed to individual models.",
                  "The blend sum covers its two component families, not the full search cost or an independently measured deployment run.",
                  "No electricity, carbon, actual energy savings or causal cost-effectiveness was measured."
              ], "input_sha256": evidence, "script_sha256": sha(Path(__file__)), "new_model_fits": 0}
    for path, expected in evidence.items():
        assert sha(Path(path)) == expected
    OUT.mkdir()
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    with (OUT / "model_costs.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(systems[0]))
        writer.writeheader(); writer.writerows(systems)
    print(json.dumps({"systems": systems, "new_capacity_queue_seconds": report["new_capacity_queue_seconds"]}, indent=2))

if __name__ == "__main__":
    main()
