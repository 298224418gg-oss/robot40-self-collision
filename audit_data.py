"""Audit the original, author-supplied splits without modifying them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def audit(path: Path, two_d: bool) -> dict:
    n_features = 2 if two_d else 6
    total = positive = missing = 0
    lower = np.full(n_features, np.inf)
    upper = np.full(n_features, -np.inf)
    means = np.zeros(n_features)
    for chunk in pd.read_csv(path, header=None if two_d else "infer", chunksize=250_000):
        a = chunk.to_numpy(dtype=np.float64)
        x, y = a[:, :n_features], a[:, n_features]
        total += len(a)
        positive += int(np.sum(y == 1))
        missing += int(np.isnan(a).sum())
        lower = np.minimum(lower, np.nanmin(x, axis=0))
        upper = np.maximum(upper, np.nanmax(x, axis=0))
        means += np.nansum(x, axis=0)
    return {
        "rows": total,
        "collision": positive,
        "no_collision": total - positive,
        "collision_rate": positive / total,
        "missing_cells": missing,
        "feature_min": lower.tolist(),
        "feature_max": upper.tolist(),
        "feature_mean": (means / total).tolist(),
    }


def main() -> None:
    result = {}
    for folder in [RAW / "synthetic_2D", *sorted(RAW.glob("robot40_*"))]:
        if not folder.is_dir():
            continue
        two_d = folder.name == "synthetic_2D"
        result[folder.name] = {
            split: audit(folder / f"{split}_data.csv", two_d)
            for split in ("train", "test", "val")
            if (folder / f"{split}_data.csv").exists()
        }
        print(folder.name, {k: v["rows"] for k, v in result[folder.name].items()}, flush=True)
    (OUT / "data_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = []
    for dataset, splits in result.items():
        for split, values in splits.items():
            rows.append({"dataset": dataset, "split": split, **values})
    pd.DataFrame(rows).to_csv(OUT / "data_audit.csv", index=False)


if __name__ == "__main__":
    main()
