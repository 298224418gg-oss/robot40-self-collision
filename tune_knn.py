"""Tune KNN with a fixed subset of the official validation split only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from data_utils import encoding, read_split

OUT = Path(__file__).resolve().parent / "results" / "classical"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, required=True)
    args = parser.parse_args()
    target = OUT / f"robot40_1M_KNN_L{args.levels}_tuned_full.json"
    if target.exists():
        print("Already complete", target, flush=True)
        return
    begin = time.perf_counter()
    x_train, y_train = read_split("robot40_1M", "train")
    x_val, y_val = read_split("robot40_1M", "val")
    x_test, y_test = read_split("robot40_1M", "test")
    x_train = encoding(x_train, args.levels)
    x_val = encoding(x_val, args.levels)
    x_test = encoding(x_test, args.levels)
    n_val_tune = 20_000
    ks = (1, 3, 5, 9, 15, 25)
    search = []
    for p in (1, 2):
        neighbors = NearestNeighbors(n_neighbors=max(ks), p=p, n_jobs=8)
        neighbors.fit(x_train)
        distances, indices = neighbors.kneighbors(x_val[:n_val_tune])
        labels = y_train[indices]
        for k in ks:
            for weights in ("uniform", "distance"):
                if weights == "uniform":
                    probability = labels[:, :k].mean(axis=1)
                else:
                    w = 1 / np.maximum(distances[:, :k], 1e-9)
                    probability = (w * labels[:, :k]).sum(axis=1) / w.sum(axis=1)
                pred = (probability >= .5).astype(int)
                score = accuracy_score(y_val[:n_val_tune], pred)
                search.append({"p": p, "k": k, "weights": weights,
                               "tuning_validation_accuracy": score})
        print("SEARCH", "L", args.levels, "p", p,
              "seconds", round(time.perf_counter()-begin, 1), flush=True)
    # Deterministic tie break: first candidate in search order.
    best = max(search, key=lambda row: row["tuning_validation_accuracy"])
    model = KNeighborsClassifier(n_neighbors=best["k"], p=best["p"],
                                 weights=best["weights"], n_jobs=8)
    model.fit(x_train, y_train)
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
    result = {"dataset": "robot40_1M", "model": "KNN", "levels": args.levels,
              "train_rows": len(y_train), "validation_rows": len(y_val),
              "test_rows": len(y_test), "test_subset": False,
              "selection": "maximum accuracy on first 20,000 official validation rows",
              "selected_parameters": best, "tuning_results": search,
              "validation_accuracy": accuracy_score(y_val, val_pred),
              "test": {"accuracy": accuracy_score(y_test, test_pred),
                       "f1": f1_score(y_test, test_pred),
                       "precision": precision_score(y_test, test_pred),
                       "recall": recall_score(y_test, test_pred),
                       "fnr": fn / (fn + tp),
                       "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
              "elapsed_seconds": time.perf_counter()-begin}
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("SAVED", target, best, result["test"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
