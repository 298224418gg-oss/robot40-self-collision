"""Check duplicate records crossing the official 1M train/val/test boundaries."""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parent
folder = root / "data/raw/robot40_1M"
hashes = {}
for split in ("train", "val", "test"):
    frame = pd.read_csv(folder / f"{split}_data.csv")
    hashes[split] = set(pd.util.hash_pandas_object(frame, index=False).to_numpy())
counts = {f"{a}_vs_{b}": len(hashes[a] & hashes[b])
          for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
(root / "results/split_overlap_1M.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
print(counts)
