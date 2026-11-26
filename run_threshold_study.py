"""Evaluate fixed model scores under default and validation-selected thresholds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
import torch

from data_utils import encoding, read_split
from train_classical import build
from train_neural import make_model

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "threshold_study"
DATASET = "robot40_1M"
FPR_LIMIT = 0.03
DEFAULT_THRESHOLD = 0.5
MODEL_IDS = ("mlp3_raw", "mlp3_pe", "gb_raw")
NAMES = {"mlp3_raw": "MLP3 (L=0)", "mlp3_pe": "MLP3 (L=3)", "gb_raw": "Gradient boosting (L=0)"}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_official(split: str, expected: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = read_split(DATASET, split)
    if x.shape != (expected, 6) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected features in {split}: {x.shape}")
    if np.any((y != 0) & (y != 1)) or np.count_nonzero(y == 1) != expected // 2:
        raise ValueError(f"Unexpected labels in {split}")
    return x, y.astype(np.int8)


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per example")
    pred = scores >= threshold
    positive = y == 1
    tp = int(np.count_nonzero(pred & positive))
    fp = int(np.count_nonzero(pred & ~positive))
    fn = int(np.count_nonzero(~pred & positive))
    tn = int(np.count_nonzero(~pred & ~positive))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tp + tn) / len(y), "recall": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn),
            "fpr": fp / (fp + tn), "fnr": fn / (fn + tp)}


def choose_threshold(y: np.ndarray, scores: np.ndarray, cap: float = FPR_LIMIT) -> float:
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    negatives = np.count_nonzero(y == 0)
    positives = len(y) - negatives
    false_positives = np.rint(fpr * negatives).astype(int)
    true_positives = np.rint(tpr * positives).astype(int)
    eligible = np.flatnonzero(false_positives <= int(cap * negatives))
    # Primary: most collisions caught. Ties: fewest false alarms, then highest threshold.
    order = np.lexsort((-thresholds[eligible], false_positives[eligible], -true_positives[eligible]))
    winner = eligible[order[0]]
    threshold = float(thresholds[winner])
    # A threshold above the probability range also represents rejecting every prediction.
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(1.0, np.inf))
    observed = metrics(y, scores, threshold)
    if observed["fp"] != false_positives[winner] or observed["tp"] != true_positives[winner]:
        raise RuntimeError("Selected threshold does not reproduce its validation operating point")
    return threshold


def load_mlp(level: int):
    checkpoint = RESULTS / "neural" / f"{DATASET}_MLP3_L{level}_e100_s42.pt"
    model = make_model("MLP3", 6 * (1 + 2 * level))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    @torch.inference_mode()
    def predict(joints: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(encoding(joints, level))
        logits = torch.cat([model(batch) for batch in x.split(2048)]).numpy()
        # Use double precision so the default probability cutoff matches logit >= 0.
        return expit(logits.astype(np.float64))

    return predict, {"encoding_level": level, "checkpoint": checkpoint.name,
                     "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def default_baseline_checks(test: pd.DataFrame) -> dict:
    refs = {"mlp3_raw": "neural/robot40_1M_MLP3_L0_e100_s42.json",
            "mlp3_pe": "neural/robot40_1M_MLP3_L3_e100_s42.json",
            "gb_raw": "classical/robot40_1M_GB_L0_testfull_i1000_leaf127.json"}
    checks = {}
    for name, ref in refs.items():
        saved = json.loads((RESULTS / ref).read_text(encoding="utf-8"))["test"]
        new = test[(test.model_id == name) & (test.rule == "default")].iloc[0]
        checks[name] = {"reference": ref, "confusion_count_change": {
            key: int(new[key]) - saved[key] for key in ("tn", "fp", "fn", "tp")}}
    return checks


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    print("Loading the two MLP3 checkpoints and fitting the fixed GB baseline.", flush=True)
    raw_model, raw_source = load_mlp(0)
    pe_model, pe_source = load_mlp(3)
    gb = build("GB", gb_iter=1000, gb_leaves=127)
    train_x, train_y = read_official("train", 700_000)
    with threadpool_limits(limits=8):
        gb.fit(train_x, train_y)
    del train_x, train_y
    positive_index = int(np.flatnonzero(gb.classes_ == 1)[0])

    def predict_gb(x):
        with threadpool_limits(limits=8):
            return gb.predict_proba(x)[:, positive_index]

    predictors = dict(zip(MODEL_IDS, (raw_model, pe_model, predict_gb)))
    sources = dict(zip(MODEL_IDS, (raw_source, pe_source, gb.get_params())))
    val_x, val_y = read_official("val", 100_000)
    val_scores = {name: predict(val_x) for name, predict in predictors.items()}
    chosen = {name: choose_threshold(val_y, scores) for name, scores in val_scores.items()}
    locked = {"dataset": DATASET, "positive_class": 1, "validation_fpr_cap": FPR_LIMIT,
              "selection": "Minimize validation FN at FPR <= cap; ties favor fewer FP then higher threshold",
              "prediction_rule": "collision when score >= threshold",
              "default_threshold": DEFAULT_THRESHOLD, "thresholds": chosen,
              "model_sources": sources,
              "test_history": "Official test split was previously used in the baseline experiments."}
    # Persist chosen thresholds before this run reads the official test data.
    write_json(OUT / "locked_thresholds.json", locked)
    np.savez_compressed(OUT / "validation_scores.npz", labels=val_y, **val_scores)
    print("Validation thresholds locked:", chosen, flush=True)

    test_x, test_y = read_official("test", 200_000)
    test_scores = {name: predict(test_x) for name, predict in predictors.items()}
    np.savez_compressed(OUT / "test_scores.npz", labels=test_y, **test_scores)
    rows = []
    for split, labels, all_scores in (("validation", val_y, val_scores), ("test", test_y, test_scores)):
        for name, scores in all_scores.items():
            for rule, threshold in (("default", DEFAULT_THRESHOLD), ("validation_selected", chosen[name])):
                row = {"split": split, "model_id": name, "model": NAMES[name],
                       "rule": rule, "threshold": threshold, **metrics(labels, scores, threshold)}
                row["within_3pct_fpr"] = row["fpr"] <= FPR_LIMIT
                rows.append(row)
    frame = pd.DataFrame(rows)
    test_table = frame[frame.split == "test"]
    frame[frame.split == "validation"].to_csv(OUT / "validation_threshold_results.csv", index=False)
    test_table.to_csv(OUT / "test_threshold_results.csv", index=False)
    write_json(OUT / "baseline_checks.json", default_baseline_checks(test_table))
    print(test_table[["model", "rule", "threshold", "fpr", "fnr", "fn", "accuracy"]].to_string(index=False),
          flush=True)


if __name__ == "__main__":
    main()
