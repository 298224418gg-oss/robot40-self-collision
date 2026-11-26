"""Resume-safe experiment runner; each model writes its own JSON result."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(script: str, *args: str) -> None:
    command = [PY, str(ROOT / script), *args]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def two_d() -> None:
    for level in (0, 5):
        run("train_neural.py", "--dataset", "synthetic_2D", "--model", "MLP2D",
            "--levels", str(level), "--epochs", "200")


def mlp() -> None:
    best_levels = {"MLP0": 1, "MLP1": 3, "MLP3": 3, "MLP6": 3,
                   "MLP9": 3, "MLP12": 2, "MLP16": 1}
    for name, level in best_levels.items():
        for l in (0, level):
            epochs = "200" if name == "MLP12" else "100"
            checkpoint = ["--save-model"] if name == "MLP3" else []
            run("train_neural.py", "--dataset", "robot40_1M", "--model", name,
                "--levels", str(l), "--epochs", epochs, *checkpoint)


def nerf() -> None:
    for name, level in (("NeRF", 1), ("NeRF_MLP", 2), ("NeRF_MLP_BN", 5)):
        for l in (0, level):
            run("train_neural.py", "--dataset", "robot40_1M", "--model", name,
                "--levels", str(l), "--epochs", "15", "--batch-size", "4096",
                "--save-model")


def classical() -> None:
    best_levels = {"LDA": 18, "SVM": 4, "GNB": 1,
                   "KNN": 1, "RF": 1, "GB": 3}
    for name, level in best_levels.items():
        for l in (0, level):
            if name == "KNN":
                run("tune_knn.py", "--levels", str(l))
                continue
            kwargs = ["--gb-iter", "1000", "--gb-leaves", "127"] if name == "GB" else []
            run("train_classical.py", "--dataset", "robot40_1M", "--model", name,
                "--levels", str(l), *kwargs)


def sizes() -> None:
    for size in ("100k", "200k", "500k", "1M", "2M", "5M"):
        for l in (0, 1):
            run("train_neural.py", "--dataset", f"robot40_{size}", "--model", "MLP1",
                "--levels", str(l), "--epochs", "30", "--batch-size", "4096",
                "--report-train-accuracy")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["two_d", "mlp", "nerf", "classical", "sizes", "all"])
    phase = p.parse_args().phase
    phases = {"two_d": two_d, "mlp": mlp, "nerf": nerf,
              "classical": classical, "sizes": sizes}
    if phase == "all":
        for fn in phases.values():
            fn()
    else:
        phases[phase]()
