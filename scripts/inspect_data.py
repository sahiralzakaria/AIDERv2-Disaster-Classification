"""Inspect AIDERv2: counts, image sizes, duplicates across splits and sample images.

Usage:  python scripts/inspect_data.py
Output: outputs/eda/data_report.json, near_duplicates.csv, samples/*.jpg
"""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs" / "eda"
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_DISTANCE = 4  # Hamming distance between 64-bit difference hashes


def split_of(part):
    p = part.lower()
    return "train" if "train" in p else "val" if "val" in p else "test" if "test" in p else None


def class_of(folder):
    f = folder.lower()
    for key, name in (("earthquake", "Earthquake"), ("collapse", "Earthquake"),
                      ("flood", "Flood"), ("fire", "Fire"), ("normal", "Normal")):
        if key in f:
            return name
    return None


def dhash(img):
    a = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def main():
    rows, bad, unknown = [], [], []
    for path in sorted(RAW.rglob("*")):
        if path.suffix.lower() not in EXT or "__MACOSX" in path.parts:
            continue
        rel = path.relative_to(RAW)
        split, label = split_of(rel.parts[0]), class_of(path.parent.name)
        if split is None or label is None:
            unknown.append(str(rel))
            continue
        try:
            with Image.open(path) as im:
                size, mode = im.size, im.mode
                h = dhash(im)
        except OSError:
            bad.append(str(rel))
            continue
        rows.append((split, label, path, size, mode, hashlib.md5(path.read_bytes()).hexdigest(), h))
        if len(rows) % 2000 == 0:
            print(len(rows), "images read")
    if not rows:
        raise SystemExit(f"No images found under {RAW}. Run download_data.py first.")

    OUT.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    for r in rows:
        counts[r[0]][r[1]] += 1
    widths = np.array([r[3][0] for r in rows])
    heights = np.array([r[3][1] for r in rows])

    by_md5 = defaultdict(list)
    for r in rows:
        by_md5[r[5]].append(r)
    exact = [g for g in by_md5.values() if len(g) > 1]
    exact_cross = [g for g in exact if len({r[0] for r in g}) > 1]

    pairs = []
    train = [r for r in rows if r[0] == "train"]
    val = [r for r in rows if r[0] == "val"]
    test = [r for r in rows if r[0] == "test"]
    for queries, refs in ((val, train), (test, train), (test, val)):
        if not queries or not refs:
            continue
        bank = np.stack([r[6] for r in refs])
        for q in queries:
            dist = np.unpackbits(bank ^ q[6], axis=1).sum(axis=1)
            i = int(dist.argmin())
            if dist[i] <= MAX_DISTANCE:
                pairs.append((q[0], str(q[2].relative_to(RAW)), refs[i][0],
                              str(refs[i][2].relative_to(RAW)), int(dist[i]), q[1] == refs[i][1]))
    with open(OUT / "near_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "matched_split", "matched_image", "distance", "same_label"])
        w.writerows(pairs)

    samples = OUT / "samples"
    samples.mkdir(exist_ok=True)
    rng = random.Random(42)
    for label in sorted({r[1] for r in train}):
        for k, r in enumerate(rng.sample([r for r in train if r[1] == label], 3), 1):
            shutil.copy(r[2], samples / f"{label}_{k}{r[2].suffix.lower()}")

    report = {
        "total_images": len(rows),
        "counts": {s: dict(c) for s, c in counts.items()},
        "width_min_median_max": [int(widths.min()), int(np.median(widths)), int(widths.max())],
        "height_min_median_max": [int(heights.min()), int(np.median(heights)), int(heights.max())],
        "most_common_sizes": Counter(f"{r[3][0]}x{r[3][1]}" for r in rows).most_common(10),
        "colour_modes": Counter(r[4] for r in rows),
        "exact_duplicate_groups": len(exact),
        "exact_duplicate_groups_across_splits": len(exact_cross),
        "near_duplicate_queries_across_splits": dict(Counter(f"{p[0]}->{p[2]}" for p in pairs)),
        "unreadable_files": bad,
        "unrecognised_files": unknown[:50],
        "unrecognised_count": len(unknown),
    }
    (OUT / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
