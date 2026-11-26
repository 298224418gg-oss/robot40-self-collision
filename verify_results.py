"""Check the report's headline results against the included saved runs."""
from collections import defaultdict
from csv import DictReader
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parent / "results"

def records(path):
    with (RESULTS / path).open(newline="", encoding="utf-8") as f:
        return list(DictReader(f))

def main():
    evidence = json.loads((RESULTS / "study_evidence.json").read_text(encoding="utf-8"))
    pairs = evidence["baseline"]
    metrics = (("accuracy", 1), ("fnr", -1), ("fpr", -1))
    improvements = [
        sum(sign * (p[f"pe_{k}"] - p[f"raw_{k}"]) > 0 for p in pairs)
        for k, sign in metrics
    ]
    assert len(pairs) == 13 and improvements == [10, 8, 10]

    thresholds = {r["rule"]: r for r in records("threshold_study/test_threshold_results.csv")
                  if r["model_id"] == "gb_raw"}
    reduction = int(thresholds["default"]["fn"]) - int(thresholds["validation_selected"]["fn"])
    increase = int(thresholds["validation_selected"]["fp"]) - int(thresholds["default"]["fp"])
    assert (reduction, increase) == (1225, 1280)

    paired = defaultdict(list)
    for r in records("mlp_capacity_comparison/paired_trials.csv"):
        paired[r["test_set"], r["architecture"], float(r["validation_cap"])].append(r)
    for r in records("mlp_capacity_comparison/mlp_capacity_summary.csv"):
        group = paired[r["test_set"], r["architecture"], float(r["validation_cap"])]
        assert {int(row["seed"]) for row in group} == {42, 43, 44}
        assert sum(float(row["fpr"]) <= .03 for row in group) == int(r["runs_in_budget"])
        for metric in ("fnr", "fpr"):
            rates = [float(row[metric]) for row in group]
            assert isclose(mean(rates), float(r[metric + "_mean"]))
            assert isclose(stdev(rates), float(r[metric + "_sd"]))
    print("Verified baseline directions, threshold count changes, and paired-seed MLP summaries.")

if __name__ == "__main__":
    main()
