"""Classical model families from Table 4 on the author's official splits."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from data_utils import encoding, read_split

OUT = Path(__file__).resolve().parent / "results" / "classical"
OUT.mkdir(parents=True, exist_ok=True)


def build(name: str, neighbors: int = 5, gb_iter: int = 150, gb_leaves: int = 31):
    if name == "LDA":
        return LinearDiscriminantAnalysis(solver="lsqr")
    if name == "GNB":
        return GaussianNB()
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=25, min_samples_leaf=2,
                                      n_jobs=8, random_state=42)
    if name == "GB":
        return HistGradientBoostingClassifier(max_iter=gb_iter, max_leaf_nodes=gb_leaves,
                                              learning_rate=0.1, random_state=42)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=neighbors, algorithm="auto", n_jobs=8)
    if name == "SVM":
        return LinearSVC(C=1.0, dual=False, max_iter=3000, random_state=42)
    raise ValueError(name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="robot40_1M")
    p.add_argument("--model", choices=["LDA", "GNB", "RF", "GB", "KNN", "SVM"], required=True)
    p.add_argument("--levels", type=int, default=0)
    p.add_argument("--test-limit", type=int, default=0,
                   help="For costly KNN; deterministic prefix of the official test split.")
    p.add_argument("--neighbors", type=int, default=5)
    p.add_argument("--gb-iter", type=int, default=150)
    p.add_argument("--gb-leaves", type=int, default=31)
    args = p.parse_args()
    key = f"{args.dataset}_{args.model}_L{args.levels}_test{args.test_limit or 'full'}"
    if args.model == "KNN":
        key += f"_k{args.neighbors}"
    if args.model == "GB":
        key += f"_i{args.gb_iter}_leaf{args.gb_leaves}"
    target = OUT / f"{key}.json"
    if target.exists():
        print("Already complete:", target, flush=True)
        return
    start = time.perf_counter()
    train_x, train_y = read_split(args.dataset, "train")
    val_x, val_y = read_split(args.dataset, "val")
    test_x, test_y = read_split(args.dataset, "test")
    if args.test_limit:
        test_x, test_y = test_x[:args.test_limit], test_y[:args.test_limit]
    model = build(args.model, args.neighbors, args.gb_iter, args.gb_leaves)
    if args.model == "LDA" and args.levels == 0:
        model.set_params(solver="svd")
    x = encoding(train_x, args.levels)
    print("FITTING", key, x.shape, flush=True)
    model.fit(x, train_y)
    fit_seconds = time.perf_counter() - start
    val_pred = model.predict(encoding(val_x, args.levels))
    test_pred = model.predict(encoding(test_x, args.levels))
    tn, fp, fn, tp = confusion_matrix(test_y, test_pred, labels=[0, 1]).ravel()
    result = {"dataset": args.dataset, "model": args.model, "levels": args.levels,
              "train_rows": len(train_y), "validation_rows": len(val_y),
              "test_rows": len(test_y), "test_subset": bool(args.test_limit),
              "estimator": str(model), "validation_accuracy": accuracy_score(val_y, val_pred),
              "test": {"accuracy": accuracy_score(test_y, test_pred),
                       "f1": f1_score(test_y, test_pred),
                       "precision": precision_score(test_y, test_pred),
                       "recall": recall_score(test_y, test_pred),
                       "fnr": fn / (fn + tp),
                       "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
              "fit_seconds": fit_seconds, "elapsed_seconds": time.perf_counter() - start}
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("SAVED", target, "accuracy", result["test"]["accuracy"],
          "seconds", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
