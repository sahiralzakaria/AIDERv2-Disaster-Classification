"""Build the 'official' and 'clean' split manifests. The raw files are never modified.

Option A: the official test set is kept unchanged. A training image is dropped when it
duplicates a validation or test image; a validation image is dropped when it duplicates a
test image.

Duplicate rule (pixel based; r and MAE are the correlation and mean absolute error of 32x32
thumbnails, d is the dHash distance), applied regardless of the class labels:
  identical file (MD5), or (r >= 0.85 and MAE <= 21), or (d <= 4 and r >= 0.75).
This is the rule that produced the splits used in all reported experiments. It is a heuristic:
some removals, especially pairs with different labels (sky or water scenes), are likely false
matches, and some frames of the same video and mirrored, rotated or cropped copies are missed.

Output: data/splits/{official,clean}.csv, stats.json
        outputs/eda/duplicates_removed.csv, duplicate_review.png, borderline_review.png
"""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidnet.common import CLASSES, RAW, ROOT, SPLITS, save_json  # noqa: E402

EDA = ROOT / "outputs" / "eda"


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


def features(path):
    data = path.read_bytes()
    with Image.open(path) as handle:
        im = handle.convert("RGB")
    thumb = np.asarray(im.resize((32, 32), Image.BOX), np.float32).ravel()
    gray = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    full = np.asarray(im, np.float64) / 255.0
    return hashlib.md5(data).hexdigest(), thumb, bits, full


def unit(t):
    z = t - t.mean(1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)


def find_duplicates(queries, refs):
    """For each query return (ref_index, r, mae, dhash_distance, is_duplicate, score) of its best match."""
    rz, rb = unit(refs["thumb"]), refs["bits"].astype(np.float32)
    md5 = {m: i for i, m in enumerate(refs["md5"])}
    out = []
    for q, (z, thumb, bits, m) in enumerate(zip(unit(queries["thumb"]), queries["thumb"],
                                                  queries["bits"].astype(np.float32), queries["md5"])):
        r = rz @ z
        ham = np.abs(rb - bits).sum(1)
        cand = np.flatnonzero((r >= 0.75) & ((r >= 0.85) | (ham <= 4)))
        mae = np.abs(refs["thumb"][cand] - thumb).mean(1)
        ok = ((r[cand] >= 0.85) & (mae <= 21)) | (ham[cand] <= 4)
        if m in md5:
            j, dup = md5[m], True
        elif ok.any():
            j, dup = int(cand[ok][np.argmax(r[cand][ok])]), True
        else:
            j, dup = int(np.argmax(r)), False
        out.append((j, float(r[j]), float(np.abs(refs["thumb"][j] - thumb).mean()), int(ham[j]), dup))
    return out


def sheet(pairs, path):
    """Side-by-side pairs for visual checking of the duplicate rule."""
    if not pairs:
        return
    rows = (len(pairs) + 1) // 2
    canvas = Image.new("RGB", (920, rows * 245), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (a, b, text) in enumerate(pairs):
        x, y = (k % 2) * 465, (k // 2) * 245
        draw.text((x + 4, y + 3), text, fill="black")
        for n, p in enumerate((a, b)):
            with Image.open(RAW / p) as im:
                canvas.paste(im.convert("RGB").resize((224, 224)), (x + 4 + n * 226, y + 17))
    canvas.save(path)


def write_manifest(name, rows):
    with open(SPLITS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "path", "label"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    rows, thumbs, bits, md5 = [], [], [], []
    total, total_sq, n_pix = np.zeros(3), np.zeros(3), []
    for path in sorted(RAW.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or "__MACOSX" in path.parts:
            continue
        rel = path.relative_to(RAW)
        split, label = split_of(rel.parts[0]), class_of(path.parent.name)
        if split is None or label is None:
            continue
        m, t, b, full = features(path)
        rows.append({"split": split, "path": rel.as_posix(), "label": label})
        thumbs.append(t)
        bits.append(b)
        md5.append(m)
        n_pix.append((full.reshape(-1, 3).mean(0), (full.reshape(-1, 3) ** 2).mean(0)))
        if len(rows) % 2000 == 0:
            print(len(rows), "images read", flush=True)
    if not rows:
        raise SystemExit(f"No images under {RAW}")
    thumbs, bits = np.stack(thumbs), np.stack(bits)
    index = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val", "test")}
    pack = lambda ids: {"thumb": thumbs[ids], "bits": bits[ids], "md5": [md5[i] for i in ids]}

    dropped, borderline = {}, []
    for query, ref in (("val", "test"), ("train", "test"), ("train", "val")):
        print(f"comparing {query} with {ref}", flush=True)
        q_ids, r_ids = index[query], index[ref]
        if not q_ids or not r_ids:
            continue
        for qi, (j, r, mae, ham, dup) in zip(q_ids, find_duplicates(pack(q_ids), pack(r_ids))):
            info = {"split": query, "image": rows[qi]["path"], "label": rows[qi]["label"],
                    "matched_split": ref, "matched_image": rows[r_ids[j]]["path"],
                    "matched_label": rows[r_ids[j]]["label"], "r": round(r, 4),
                    "mae": round(mae, 2), "dhash": ham}
            if dup:
                dropped.setdefault(qi, info)
            elif r >= 0.85:
                borderline.append(info)

    SPLITS.mkdir(parents=True, exist_ok=True)
    EDA.mkdir(parents=True, exist_ok=True)
    clean = [r for i, r in enumerate(rows) if i not in dropped]
    write_manifest("official", rows)
    write_manifest("clean", clean)
    removed = list(dropped.values())
    if removed:
        with open(EDA / "duplicates_removed.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(removed[0]))
            w.writeheader()
            w.writerows(removed)
    rng = np.random.default_rng(42)
    for items, name in ((removed, "duplicate_review.png"), (borderline, "borderline_review.png")):
        pick = [items[i] for i in rng.permutation(len(items))[:24]]
        sheet([(p["image"], p["matched_image"], f"r={p['r']} mae={p['mae']} d={p['dhash']} "
                f"{p['label']}/{p['matched_label']}") for p in pick], EDA / name)

    train_ids = [i for i in index["train"] if i not in dropped]
    mean = np.mean([n_pix[i][0] for i in train_ids], 0)
    std = np.sqrt(np.mean([n_pix[i][1] for i in train_ids], 0) - mean ** 2)
    counts = {name: {s: dict(Counter(r["label"] for r in m if r["split"] == s)) for s in index}
              for name, m in (("official", rows), ("clean", clean))}
    stats = {"mean": mean.round(4).tolist(), "std": std.round(4).tolist(), "counts": counts,
             "removed": dict(Counter(f"{p['split']} duplicating {p['matched_split']}" for p in removed)),
             "removed_with_different_label": sum(p["label"] != p["matched_label"] for p in removed),
             "borderline_not_removed": len(borderline)}
    save_json(stats, SPLITS / "stats.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(CLASSES))
    for k, name in enumerate(("official", "clean")):
        values = [counts[name]["train"].get(c, 0) for c in CLASSES]
        bars = ax.bar(x + (k - 0.5) * 0.38, values, 0.38, label=f"{name} train")
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EDA / "train_distribution.png", dpi=200)
    print((SPLITS / "stats.json").read_text())


if __name__ == "__main__":
    main()
