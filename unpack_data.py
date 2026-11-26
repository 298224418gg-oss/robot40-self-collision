"""Restore the author's original CSV splits and verify their SHA-256 hashes."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

def main():
    datasets = ROOT / "datasets"
    manifest_path = datasets / "manifest.json"
    if not manifest_path.is_file():
        datasets = ROOT
        manifest_path = ROOT / "dataset-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_results = ROOT / "saved_results.zip"
    if saved_results.is_file() and not (ROOT / "results").exists():
        with ZipFile(saved_results) as archive:
            archive.extractall(ROOT)
        print("Restored the saved experiment records")
    for item in manifest:
        csv_file = ROOT / "data" / "raw" / item["folder"] / item["file"]
        with ZipFile(datasets / item["archive"]) as archive:
            data = archive.read(item["file"])
        if len(data) != item["bytes"] or sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Checksum failed for {item['archive']}")
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        if csv_file.exists() and sha256(csv_file.read_bytes()).hexdigest() != item["sha256"]:
            raise FileExistsError(f"Existing file differs from the released CSV: {csv_file}")
        if not csv_file.exists():
            csv_file.write_bytes(data)
        print(f"Verified {item['folder']}/{item['file']}: {item['rows']:,} poses")

if __name__ == "__main__":
    main()
