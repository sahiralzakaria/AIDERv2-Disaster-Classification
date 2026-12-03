"""Classification metrics computed from the confusion matrix (rows: true, columns: predicted)."""
import numpy as np

from .common import CLASSES


def confusion_matrix(y_true, y_pred, k=len(CLASSES)):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def summarize(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
    }


def report_text(s):
    lines = [f"{'class':12s} {'precision':>9s} {'recall':>9s} {'f1':>9s} {'support':>8s}"]
    for c, v in s["per_class"].items():
        lines.append(f"{c:12s} {v['precision']:9.4f} {v['recall']:9.4f} {v['f1']:9.4f} {v['support']:8d}")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        lines.append(f"{key:16s} {s[key]:.4f}")
    return "\n".join(lines) + "\n"
