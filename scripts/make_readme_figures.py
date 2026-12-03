"""Draw the figures shown in README.md from the evaluated runs.

Usage:  python scripts/make_readme_figures.py
Needs:  outputs/runs/<experiment>/seed<n>/test/*.json and outputs/eda/samples/ (from the other scripts)
Output: docs/figures/*.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ROOT = Path(ap.parse_args().root)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidnet import corruptions  # noqa: E402

CLASSES = ["Earthquake", "Fire", "Flood", "Normal"]
EXPERIMENTS = ["baseline", "degradation", "eca", "baseline_official"]
SEEDS = [0, 1, 2]
LABEL = {"baseline": "Baseline", "degradation": "+ Degradation aug.", "eca": "+ ECA",
         "baseline_official": "Baseline (official split)"}
COLOR = {"baseline": "#7f8c9a", "degradation": "#2563eb", "eca": "#d97706", "baseline_official": "#b8c2cc"}
NAMES = {"motion_blur": "Motion blur", "gaussian_noise": "Gaussian noise", "low_light": "Low light", "jpeg": "JPEG",
         "fog": "Fog*", "low_resolution": "Low resolution*"}
KINDS = corruptions.TRAIN_TYPES + corruptions.HELD_OUT
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def run(e, s):
    return ROOT / "outputs" / "runs" / e / f"seed{s}" / "test"


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


summary = {e: [load(run(e, s) / "summary.json") for s in SEEDS] for e in EXPERIMENTS}
corrupted = {e: [load(run(e, s) / "corrupted.json") for s in SEEDS] for e in EXPERIMENTS}

# Sample images: three training images per class (chosen with seed 42 by inspect_data.py).
fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6))
for j, c in enumerate(CLASSES):
    for i in range(3):
        with Image.open(ROOT / "outputs" / "eda" / "samples" / f"{c}_{i + 1}.png") as im:
            axes[i, j].imshow(im.convert("RGB"))
        bare(axes[i, j])
    axes[0, j].set_title(c)
fig.tight_layout()
fig.savefig(OUT / "samples_grid.png", dpi=150)
plt.close(fig)

# Corruptions: one training image, the six corruptions at severities 1-3 (fixed seed per image).
with Image.open(ROOT / "outputs" / "eda" / "samples" / "Flood_1.png") as im:
    base = np.asarray(im.convert("RGB").resize((224, 224)), np.float32) / 255
fig, axes = plt.subplots(3, 7, figsize=(10, 4.6))
for i, severity in enumerate((1, 2, 3)):
    axes[i, 0].imshow(base)
    for j, kind in enumerate(KINDS, 1):
        axes[i, j].imshow(corruptions.apply_fixed(base, kind, severity, key="readme"))
        if i == 0:
            axes[i, j].set_title(NAMES[kind])
    for ax in axes[i]:
        bare(ax)
    axes[i, 0].set_ylabel(f"severity {severity}")
axes[0, 0].set_title("Clean")
fig.tight_layout()
fig.savefig(OUT / "corruptions_grid.png", dpi=150)
plt.close(fig)

# Overview: clean and corrupted macro-F1, mean of three seeds (bars) and each seed (dots).
keys = [("clean_macro_f1", "Clean test"), ("seen_types_macro_f1", "Corruptions used in training"),
        ("held_out_types_macro_f1", "Held-out corruptions")]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (key, title) in zip(axes, keys):
    for x, e in enumerate(EXPERIMENTS):
        v = np.array([s[key] for s in summary[e]]) * 100
        ax.bar(x, v.mean(), 0.7, color=COLOR[e])
        ax.scatter(x + np.array([-0.12, 0, 0.12]), v, s=10, color="black", zorder=3)
        ax.text(x, v.mean() / 2, f"{v.mean():.1f}", ha="center", va="center", fontsize=9,
                color="black" if e == "baseline_official" else "white")
    ax.set_title(title)
    ax.set_xticks(range(4), ["Base", "+Degr.", "+ECA", "Base\n(official)"])
    ax.set_ylim(0, 102)
axes[0].set_ylabel("Macro-F1 (%)")
fig.tight_layout()
fig.savefig(OUT / "results_overview.png", dpi=150)
plt.close(fig)

# Macro-F1 against corruption severity, mean of three seeds.
fig, axes = plt.subplots(1, 6, figsize=(12, 3), sharey=True)
for ax, kind in zip(axes, KINDS):
    for e in ("baseline", "degradation", "eca"):
        clean = np.mean([s["clean_macro_f1"] for s in summary[e]])
        ys = [clean] + [np.mean([r["macro_f1"] for d in corrupted[e] for r in d
                                 if r["corruption"] == kind and r["severity"] == sev]) for sev in (1, 2, 3)]
        ax.plot(range(4), np.array(ys) * 100, "o-", ms=3.5, color=COLOR[e],
                lw=2 if e == "degradation" else 1.3, label=LABEL[e])
    ax.set_title(NAMES[kind])
    ax.set_xticks(range(4), ["clean", "1", "2", "3"])
    ax.set_xlabel("severity")
    ax.set_ylim(15, 100)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Macro-F1 (%)")
axes[0].legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "robustness_by_severity.png", dpi=150)
plt.close(fig)

# Recall per class, clean test and the mean over all 18 corrupted copies.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, (part, title) in zip(axes, (("clean", "Clean test"), ("corrupted", "Corrupted test (all 18 copies)"))):
    for k, e in enumerate(("baseline", "degradation")):
        if part == "clean":
            v = [np.mean([load(run(e, s) / "clean.json")["per_class"][c]["recall"] for s in SEEDS]) for c in CLASSES]
        else:
            v = [np.mean([r["recall"][c] for d in corrupted[e] for r in d]) for c in CLASSES]
        bars = ax.bar(np.arange(4) + (k - 0.5) * 0.38, np.array(v) * 100, 0.38, color=COLOR[e], label=LABEL[e])
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(4), CLASSES)
    ax.set_title(title)
    ax.set_ylim(0, 105)
axes[0].set_ylabel("Recall (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "per_class_recall.png", dpi=150)
plt.close(fig)
print("Figures written to", OUT)
