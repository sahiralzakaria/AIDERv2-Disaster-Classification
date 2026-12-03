"""Collect all evaluated runs into one table (mean and standard deviation over seeds).

Output: outputs/results/summary.csv, summary.md, robustness.png, per_class_recall.csv
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidnet import corruptions  # noqa: E402
from aidnet.common import CLASSES, ROOT, RUNS, load_json  # noqa: E402


def main():
    groups = defaultdict(list)
    for summary in sorted(RUNS.glob("*/seed*/test/summary.json")):
        run = summary.parents[1]
        if run.parent.name.endswith("_quick"):
            continue
        groups[run.parent.name].append(run)
    if not groups:
        raise SystemExit("No evaluated runs found.")
    out = ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["clean_accuracy", "clean_macro_f1", "clean_weighted_f1", "seen_types_macro_f1", "held_out_types_macro_f1"]
    table, recalls = [], []
    for name, runs in groups.items():
        values = {k: np.array([load_json(r / "test" / "summary.json")[k] for r in runs]) for k in keys}
        row = {"model": name, "seeds": len(runs), "parameters": load_json(runs[0] / "run.json")["parameters"]}
        for k, v in values.items():
            row[k] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"
        table.append(row)
        for c in CLASSES:
            clean = [load_json(r / "test" / "clean.json")["per_class"][c]["recall"] for r in runs]
            bad = [np.mean([x["recall"][c] for x in load_json(r / "test" / "corrupted.json")]) for r in runs]
            recalls.append({"model": name, "class": c, "clean_recall": round(float(np.mean(clean)), 4),
                            "corrupted_recall": round(float(np.mean(bad)), 4)})
    for filename, data in (("summary.csv", table), ("per_class_recall.csv", recalls)):
        with open(out / filename, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    md = ["| " + " | ".join(table[0]) + " |", "|" + "---|" * len(table[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in table]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    types = corruptions.TRAIN_TYPES + corruptions.HELD_OUT
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, kind in zip(axes.ravel(), types):
        for name, runs in groups.items():
            curve = [np.mean([load_json(r / "test" / "clean.json")["macro_f1"] for r in runs])]
            for s in (1, 2, 3):
                curve.append(np.mean([x["macro_f1"] for r in runs for x in load_json(r / "test" / "corrupted.json")
                                      if x["corruption"] == kind and x["severity"] == s]))
            ax.plot(range(4), curve, marker="o", label=name)
        ax.set_title(kind + (" (held out)" if kind in corruptions.HELD_OUT else ""))
        ax.set_xticks(range(4), ["clean", "1", "2", "3"])
        ax.set_ylabel("Macro-F1")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=200)


if __name__ == "__main__":
    main()
