"""Train one configuration with one seed. Uses only the train and validation splits.

Usage:  python scripts/train.py --config configs/baseline.json --seed 0
Add --resume to continue an interrupted run.
"""
import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidnet import plots  # noqa: E402
from aidnet.common import CLASSES, RUNS, SPLITS, load_json, read_manifest, save_json, set_seed  # noqa: E402
from aidnet.data import AiderDataset, make_loader  # noqa: E402
from aidnet.engine import run_epoch  # noqa: E402
from aidnet.model import build_model, count_parameters  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="override (for quick tests)")
    ap.add_argument("--limit", type=int, help="use only every N-th image (for quick tests)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_json(args.config)
    if args.epochs:
        cfg["epochs"] = args.epochs
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = cfg["name"] + ("_quick" if args.limit or args.epochs else "")
    out = RUNS / name / f"seed{args.seed}"
    if (out / "history.json").exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run. Use --resume or delete the folder.")
    out.mkdir(parents=True, exist_ok=True)

    stats = load_json(SPLITS / "stats.json")
    step = args.limit or 1
    train_rows = read_manifest(cfg["manifest"], "train")[::step]
    val_rows = read_manifest(cfg["manifest"], "val")[::step]
    common = {"mean": stats["mean"], "std": stats["std"], "size": cfg["image_size"]}
    train_set = AiderDataset(train_rows, augment=True, degrade_prob=cfg["degrade_prob"], **common)
    val_set = AiderDataset(val_rows, **common)
    train_loader = make_loader(train_set, cfg["batch_size"], cfg["workers"], shuffle=True, seed=args.seed)
    val_loader = make_loader(val_set, cfg["batch_size"], cfg["workers"])

    model = build_model(cfg).to(device)
    n = Counter(r["label"] for r in train_rows)
    weights = torch.tensor([math.sqrt(len(train_rows) / (len(CLASSES) * max(n[c], 1))) for c in CLASSES],
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    warmup, total = cfg["warmup_epochs"] * steps, cfg["epochs"] * steps

    def schedule(s):
        if s < warmup:
            return (s + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min((s - warmup) / max(total - warmup, 1), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"] and device.type == "cuda")

    history, best, stale, start = [], -1.0, 0, 1
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        for obj, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        history, best, stale, start = ck["history"], ck["best"], ck["stale"], ck["epoch"] + 1
        train_loader.generator.manual_seed(args.seed + 1000 * start)

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    info = {"config": cfg, "seed": args.seed, "device": gpu, "torch": torch.__version__,
            "parameters": count_parameters(model), "train_images": len(train_rows), "val_images": len(val_rows),
            "class_weights": weights.cpu().tolist()}
    save_json(info, out / "run.json")
    print(f"{name} seed={args.seed} device={gpu} parameters={info['parameters']:,}", flush=True)

    for epoch in range(start, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        t0 = time.time()
        tr, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, scaler, cfg["amp"])
        va, _, _ = run_epoch(model, val_loader, criterion, device, amp=cfg["amp"])
        history.append({"epoch": epoch, "seconds": round(time.time() - t0, 1), "lr": optimizer.param_groups[0]["lr"],
                        **{f"train_{k}": tr[k] for k in ("loss", "accuracy", "macro_f1")},
                        **{f"val_{k}": va[k] for k in ("loss", "accuracy", "macro_f1")}})
        improved = va["macro_f1"] > best
        best, stale = (va["macro_f1"], 0) if improved else (best, stale + 1)
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": best, "config": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best": best, "stale": stale, "epoch": epoch}, out / "last.pt")
        save_json(history, out / "history.json")
        plots.curves(history, out / "curves.png")
        print(f"epoch {epoch:3d}  train loss {tr['loss']:.4f}  val loss {va['loss']:.4f}  "
              f"val macro-F1 {va['macro_f1']:.4f}  {history[-1]['seconds']}s{'  *' if improved else ''}", flush=True)
    (out / "done").write_text(f"best val macro-F1 {best:.4f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
