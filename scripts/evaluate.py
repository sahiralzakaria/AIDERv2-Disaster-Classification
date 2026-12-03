"""Final evaluation of a trained run on the official test set, clean and corrupted.

Usage:  python scripts/evaluate.py --run outputs/runs/baseline/seed0
Do not use these results to choose settings: choose on validation, then evaluate.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidnet import corruptions, plots  # noqa: E402
from aidnet.common import CLASSES, SPLITS, load_json, read_manifest, save_json, set_seed  # noqa: E402
from aidnet.data import AiderDataset, make_loader  # noqa: E402
from aidnet.engine import run_epoch  # noqa: E402
from aidnet.metrics import report_text  # noqa: E402
from aidnet.model import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    run = Path(args.run)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    stats = load_json(SPLITS / "stats.json")
    rows = read_manifest(cfg["manifest"], "test")[::args.limit or 1]
    criterion = nn.CrossEntropyLoss()

    def evaluate(corruption=None):
        ds = AiderDataset(rows, stats["mean"], stats["std"], cfg["image_size"], corruption=corruption)
        result = run_epoch(model, make_loader(ds, cfg["batch_size"], cfg["workers"]), criterion, device, amp=False)
        return ds, result

    ds, (clean, y, probs) = evaluate()
    out = run / "test"
    out.mkdir(exist_ok=True)
    save_json(clean, out / "clean.json")
    (out / "classification_report.txt").write_text(report_text(clean), encoding="utf-8")
    plots.confusion(clean["confusion_matrix"], out / "confusion_matrix.png", f"{cfg['name']} - clean test")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "predicted"] + [f"p_{c}" for c in CLASSES])
        for r, t, p in zip(rows, y, probs):
            w.writerow([r["path"], CLASSES[t], CLASSES[p.argmax()]] + [f"{v:.5f}" for v in p])
    plots.errors(model, ds, rows, y, probs, device, out / "misclassified_gradcam.png")
    print(report_text(clean))

    results = []
    for name in corruptions.TRAIN_TYPES + corruptions.HELD_OUT:
        for severity in (1, 2, 3):
            _, (s, _, _) = evaluate((name, severity))
            results.append({"corruption": name, "severity": severity,
                            "held_out": name in corruptions.HELD_OUT, "accuracy": s["accuracy"],
                            "macro_f1": s["macro_f1"],
                            "recall": {c: s["per_class"][c]["recall"] for c in CLASSES}})
            print(f"{name:15s} severity {severity}: macro-F1 {s['macro_f1']:.4f}", flush=True)
    save_json(results, out / "corrupted.json")
    mean = lambda held: float(np.mean([r["macro_f1"] for r in results if r["held_out"] == held]))
    save_json({"clean_macro_f1": clean["macro_f1"], "clean_weighted_f1": clean["weighted_f1"],
               "clean_accuracy": clean["accuracy"], "seen_types_macro_f1": mean(False),
               "held_out_types_macro_f1": mean(True)}, out / "summary.json")


if __name__ == "__main__":
    main()
