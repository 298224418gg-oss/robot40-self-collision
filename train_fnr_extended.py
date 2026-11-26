"""Run the matched 100-epoch MLP3 study or the wider MLP1 comparison."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import torch

from data_utils import encoding
from run_threshold_study import RESULTS, read_official, write_json
from train_fnr_mlp import PLAN, SEEDS, THREADS, train_one, validation_indices

OUT = RESULTS / "threshold_optimization_100"
CAPACITY_OUT = RESULTS / "mlp_capacity_comparison"
LEVELS = (2, 3)
EPOCHS = 100


def run(job):
    model_name, level, seed, out = job
    torch.set_num_threads(THREADS)
    train, train_y = read_official("train", 700_000)
    val, val_y = read_official("val", 100_000)
    a, _ = validation_indices(val_y)
    train_one(level, seed, torch.from_numpy(encoding(train, level)),
              torch.from_numpy(train_y.astype(np.float32)),
              torch.from_numpy(encoding(val[a], level)), val_y[a], out=out, epochs=EPOCHS,
              model_name=model_name)


def main():
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--model", choices=("MLP3", "MLP1"), default="MLP3")
    args = parser.parse_args()
    levels, out = (LEVELS, OUT) if args.model == "MLP3" else ((2,), CAPACITY_OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    config = {**PLAN, "levels": levels, "epochs": EPOCHS}
    if args.model == "MLP1":
        config.update(model="MLP1", comparison_model="MLP3", comparison_encoding_level=2,
                      primary_validation_cap=0.028)
    protocol = json.loads(json.dumps(config))
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing result directory uses a different protocol")
    write_json(path, protocol)
    # Pair L values within each seed so both levels share similar machine load.
    jobs = [(args.model, level, seed, out) for seed, level in product(SEEDS, levels)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main()
