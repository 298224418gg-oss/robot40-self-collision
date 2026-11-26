"""Reproducible CPU runs on the official paper splits.

This is a practical replication, not the paper's 10-run, 200-epoch AutoML search.
The Fourier positional encoding follows the equation in arXiv:2509.07542v2.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from torch import nn

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "neural"
OUT.mkdir(parents=True, exist_ok=True)
CONFIGS = {
    "MLP2D": (32, "relu"),
    "MLP0": (106, "tanh"), "MLP1": (176, "relu"),
    "MLP3": (51, "relu"), "MLP6": (38, "relu"),
    "MLP9": (25, "tanh"), "MLP12": (160, "tanh"),
    "MLP16": (111, "tanh"),
}


def encoding(x: np.ndarray, levels: int) -> np.ndarray:
    if not levels:
        return x.astype(np.float32, copy=False)
    pieces = [x]
    for level in range(levels):
        phase = x * (np.pi * (2**level))
        pieces.extend((np.sin(phase), np.cos(phase)))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def read_split(dataset: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    path = RAW / dataset / f"{split}_data.csv"
    frame = pd.read_csv(path, header=None if dataset == "synthetic_2D" else "infer")
    data = frame.to_numpy(dtype=np.float32)
    return data[:, :-1], data[:, -1]


class NeRF(nn.Module):
    def __init__(self, features: int, variant: str):
        super().__init__()
        widths = [256] * (8 if variant == "NeRF" else 10)
        if variant != "NeRF":
            widths[-1] = 128
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        previous = features
        for i, width in enumerate(widths):
            if i == 5:
                previous += features
            self.layers.append(nn.Linear(previous, width))
            use_bn = variant == "NeRF_MLP_BN" and i not in (7, 9)
            self.norms.append(nn.BatchNorm1d(width) if use_bn else nn.Identity())
            previous = width
        self.output = nn.Linear(previous, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if i == 5:
                h = torch.cat((h, x), dim=1)
            h = norm(layer(h))
            if len(self.layers) == 8 or i not in (7, 9):
                h = torch.relu(h)
            elif i == 9:
                h = torch.sigmoid(h)
        return self.output(h).squeeze(1)


def make_model(name: str, features: int) -> nn.Module:
    if name.startswith("NeRF"):
        return NeRF(features, name)
    width, activation = CONFIGS[name]
    act = nn.Tanh if activation == "tanh" else nn.ReLU
    if name == "MLP2D":
        return nn.Sequential(nn.Linear(features, width), act(),
                             nn.Linear(width, width), act(),
                             nn.Linear(width, 1), nn.Flatten(0))
    return nn.Sequential(nn.Linear(features, width), act(),
                         nn.Linear(width, width), act(),
                         nn.Linear(width, width), act(),
                         nn.Linear(width, 1), nn.Flatten(0))


def scores(y: np.ndarray, predicted: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, predicted),
            "f1": f1_score(y, predicted),
            "precision": precision_score(y, predicted),
            "recall": recall_score(y, predicted),
            "fnr": fn / (tp + fn),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="robot40_1M")
    p.add_argument("--model", choices=[*CONFIGS, "NeRF", "NeRF_MLP", "NeRF_MLP_BN"], default="MLP12")
    p.add_argument("--levels", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-train-accuracy", action="store_true")
    p.add_argument("--save-model", action="store_true")
    train(p.parse_args())


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    key = f"{args.dataset}_{args.model}_L{args.levels}_e{args.epochs}_s{args.seed}"
    target = OUT / f"{key}.json"
    checkpoint = OUT / f"{key}.pt"
    if target.exists() and (not args.save_model or checkpoint.exists()):
        print("Already complete:", target, flush=True)
        return
    start = time.perf_counter()
    data = {}
    for split in ("train", "val", "test"):
        x, y = read_split(args.dataset, split)
        data[split] = (torch.from_numpy(encoding(x, args.levels)), torch.from_numpy(y))
    model = make_model(args.model, data["train"][0].shape[1])
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    best_val = -1.0
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_y))
        total_loss = 0.0
        for ix in order.split(args.batch_size):
            optim.zero_grad(set_to_none=True)
            logits = model(train_x[ix])
            loss = loss_fn(logits, train_y[ix])
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(ix)
        model.eval()
        with torch.no_grad():
            val_logits = torch.cat([model(b) for b in val_x.split(args.batch_size)])
            val_loss = loss_fn(val_logits, val_y).item()
            val_acc = ((val_logits >= 0) == (val_y >= 0.5)).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_y),
                        "val_loss": val_loss, "val_accuracy": val_acc})
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            print(key, epoch, f"val_acc={val_acc:.5f}",
                  f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    test_x, test_y = data["test"]
    with torch.no_grad():
        test_logits = torch.cat([model(b) for b in test_x.split(args.batch_size)])
    predicted = (test_logits >= 0).numpy().astype(int)
    result = {"dataset": args.dataset, "model": args.model, "levels": args.levels,
              "epochs_run": args.epochs, "best_epoch": best_epoch,
              "selection": "maximum validation accuracy; first epoch breaks ties",
              "seed": args.seed, "batch_size": args.batch_size, "threads": args.threads,
              "train_rows": len(train_y), "val_rows": len(val_y), "test_rows": len(test_y),
              "test": scores(test_y.numpy().astype(int), predicted),
              "elapsed_seconds": time.perf_counter() - start, "history": history}
    if args.report_train_accuracy:
        with torch.no_grad():
            train_logits = torch.cat([model(b) for b in train_x.split(args.batch_size)])
        result["selected_epoch_train_accuracy"] = float(
            ((train_logits >= 0) == (train_y >= .5)).float().mean().item())
    if args.save_model:
        torch.save(model.state_dict(), checkpoint)
        result["checkpoint"] = str(checkpoint)
    pending = target.with_suffix(".json.tmp")
    pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending.replace(target)
    print("SAVED", target, result["test"], flush=True)


if __name__ == "__main__":
    main()
