"""Lightweight official-data loader and exact Fourier feature mapping."""
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw"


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
