"""Screen MLP encoding levels using misses at a fixed validation false alarm budget."""
from pathlib import Path
import json
import time

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from data_utils import encoding
from run_threshold_study import RESULTS, read_official, write_json
from train_neural import make_model

OUT = RESULTS / "threshold_optimization"
LEVELS = (0, 1, 2, 3)
SEEDS = (42, 43, 44)
EPOCHS = 50
BATCH_SIZE = 2048
THREADS = 4
CAPS = (0.03, 0.028)
SPLIT_SEED = 2026
PLAN = {"levels": LEVELS, "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "threads": THREADS, "validation_caps": CAPS, "split_seed": SPLIT_SEED,
        "model_selection": "Choose epoch minimizing validation-A FN under 3% FPR; earliest ties. "
                           "Choose L with lowest mean FN over the three seeds on validation A; lowest L ties.",
        "threshold_selection": "Validation B only; minimize FN under each of the two fixed FPR caps.",
        "evaluation": "Robot40 1M official test and Robot40 2M official test after removing overlaps "
                      "with any 1M split and duplicates within 2M. 2M was used in earlier sample-size work."}


def validation_indices(labels):
    return train_test_split(np.arange(len(labels)), train_size=0.5, random_state=SPLIT_SEED, stratify=labels)


def predict_logits(model, encoded):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in encoded.split(BATCH_SIZE)]).numpy()


def misses_at_cap(logits, labels, cap):
    negatives = logits[labels == 0]
    permitted_fp = int(cap * len(negatives))
    boundary_index = len(negatives) - permitted_fp - 1
    boundary = np.partition(negatives, boundary_index)[boundary_index]
    # Excluding this boundary score also excludes its ties, respecting the FP budget.
    return int(np.count_nonzero((labels == 1) & (logits <= boundary)))


def train_one(level, seed, train_x, train_y, val_x, val_y, *, epochs=EPOCHS, out=OUT, model_name="MLP3"):
    key = f"{model_name.lower()}_L{level}_s{seed}"
    record_path = out / f"{key}.json"
    model_path = out / f"{key}.pt"
    if record_path.exists() and model_path.exists():
        print("Reusing completed run", key, flush=True)
        return
    torch.manual_seed(seed)
    model = make_model(model_name, train_x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    best_misses, best_epoch, best_state = len(val_y), 0, None
    start = time.perf_counter()
    progress_path = out / f"{key}.progress.pt"
    prior_seconds = 0.0
    if progress_path.exists():
        progress = torch.load(progress_path, map_location="cpu", weights_only=True)
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        torch.set_rng_state(progress["rng_state"])
        best_state, best_misses, best_epoch = (progress[k] for k in ("best_state", "best_misses", "best_epoch"))
        history, prior_seconds = progress["history"], progress["elapsed_seconds"]
        print(f"{key}: resuming from epoch {len(history)}", flush=True)
    for epoch in range(len(history)+1, epochs+1):
        model.train()
        for indices in torch.randperm(len(train_y)).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[indices]), train_y[indices])
            loss.backward()
            optimizer.step()
        logits = predict_logits(model, val_x)
        misses = misses_at_cap(logits, val_y, CAPS[0])
        default_accuracy = float(np.mean((logits >= 0) == val_y))
        history.append({"epoch": epoch, "validation_a_fn_at_cap": misses,
                        "validation_a_default_accuracy": default_accuracy})
        if misses < best_misses:
            best_misses, best_epoch = misses, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        elapsed = prior_seconds + time.perf_counter()-start
        if epoch in (1, epochs) or epoch % 25 == 0:
            print(f"{key}: epoch {epoch:3}/{epochs}; val-A misses={misses}; elapsed {elapsed:.1f}s", flush=True)
        if epoch % 10 == 0:
            temporary = progress_path.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng_state": torch.get_rng_state(), "best_state": best_state,
                        "best_misses": best_misses, "best_epoch": best_epoch,
                        "history": history, "elapsed_seconds": elapsed}, temporary)
            temporary.replace(progress_path)
    pending_model = model_path.with_suffix(".pt.tmp")
    torch.save(best_state, pending_model)
    pending_model.replace(model_path)
    write_json(record_path, {"level": level, "seed": seed, "best_epoch": best_epoch,
                             "validation_a_fn_at_cap": best_misses,
                             "elapsed_seconds": prior_seconds + time.perf_counter()-start, "history": history})
    progress_path.unlink(missing_ok=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_file = OUT / "protocol.json"
    protocol = json.loads(json.dumps(PLAN))
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing result directory uses a different protocol")
    write_json(protocol_file, protocol)
    torch.set_num_threads(THREADS)
    train, labels = read_official("train", 700_000)
    val, val_labels = read_official("val", 100_000)
    a, _ = validation_indices(val_labels)
    train_y = torch.from_numpy(labels.astype(np.float32))
    print("Full training split and stratified validation A loaded", flush=True)
    for level in LEVELS:
        train_x = torch.from_numpy(encoding(train, level))
        val_x = torch.from_numpy(encoding(val[a], level))
        for seed in SEEDS:
            train_one(level, seed, train_x, train_y, val_x, val_labels[a])


if __name__ == "__main__":
    main()
