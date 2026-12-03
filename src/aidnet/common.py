"""Shared paths, class names, seeding and manifest helpers."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
RUNS = ROOT / "outputs" / "runs"
CLASSES = ["Earthquake", "Fire", "Flood", "Normal"]


def set_seed(seed):
    """Seed Python, NumPy and PyTorch and request deterministic cuDNN kernels."""
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_manifest(name, split=None):
    path = SPLITS / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python scripts/prepare_splits.py")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
