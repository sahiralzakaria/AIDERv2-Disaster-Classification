"""Figures: training curves, confusion matrix, misclassified images with Grad-CAM."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .common import CLASSES, RAW


def curves(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, key, title in zip(axes, ("loss", "accuracy", "macro_f1"), ("Loss", "Accuracy", "Macro-F1")):
        for part, label in (("train", "train"), ("val", "validation")):
            if f"{part}_{key}" in history[0]:
                ax.plot(epochs, [h[f"{part}_{key}"] for h in history], label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def confusion(cm, path, title):
    cm = np.asarray(cm)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def grad_cam(model, x, target, device):
    """Grad-CAM on the output of the last residual stage."""
    store = {}

    def hook(_, __, out):
        out.retain_grad()
        store["a"] = out

    handle = model.stages.register_forward_hook(hook)
    model.zero_grad()
    logits = model(x.unsqueeze(0).to(device))
    logits[0, target].backward()
    handle.remove()
    a, g = store["a"][0], store["a"].grad[0]
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0)).detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    return np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((x.shape[2], x.shape[1]), Image.BILINEAR)) / 255


def errors(model, dataset, rows, y_true, probs, device, path, n=8):
    """Most confident mistakes: original image beside Grad-CAM of the wrong prediction."""
    pred = probs.argmax(1)
    wrong = np.flatnonzero(pred != y_true)
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    if not len(wrong):
        return
    fig, axes = plt.subplots(len(wrong), 2, figsize=(5, 2.5 * len(wrong)), squeeze=False)
    for (left, right), i in zip(axes, wrong):
        with Image.open(RAW / rows[i]["path"]) as handle:
            im = handle.convert("RGB").resize((dataset.size, dataset.size))
        left.imshow(im)
        left.set_title(f"true: {CLASSES[y_true[i]]}", fontsize=9)
        right.imshow(im)
        right.imshow(grad_cam(model, dataset[i][0], int(pred[i]), device), cmap="jet", alpha=0.4)
        right.set_title(f"pred: {CLASSES[pred[i]]} ({probs[i, pred[i]]:.2f})", fontsize=9)
        left.axis("off")
        right.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
