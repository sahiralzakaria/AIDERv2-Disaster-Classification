"""Download AIDERv2 from Zenodo (record 10891054), verify MD5 checksums and extract.

Usage:  python scripts/download_data.py
Size:   about 1.5 GB of zip files; keep at least 4 GB of free disk space.
"""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/10891054"
ROOT = Path(__file__).resolve().parents[1]
ZIPS, RAW = ROOT / "data" / "zips", ROOT / "data" / "raw"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ZIPS.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD) as r:
        files = json.load(r)["files"]
    for item in files:
        name = Path(item["key"]).name
        if not name.lower().endswith(".zip"):
            continue
        target = ZIPS / name
        expected = item["checksum"].split(":", 1)[1]
        if not (target.exists() and md5(target) == expected):
            def progress(blocks, size, total, name=name):
                if total > 0:
                    print(f"\r{name}: {min(100, blocks * size * 100 // total)}%", end="")
            urllib.request.urlretrieve(item["links"]["self"], target, progress)
            print()
        if md5(target) != expected:
            raise SystemExit(f"Checksum mismatch for {name}. Delete it and run again.")
        out = RAW / target.stem
        done = out / ".extracted"
        if not done.exists():
            print(f"Extracting {name} ...")
            with zipfile.ZipFile(target) as z:
                z.extractall(out)
            done.touch()
    print("Done. Next: python scripts/inspect_data.py")


if __name__ == "__main__":
    main()
