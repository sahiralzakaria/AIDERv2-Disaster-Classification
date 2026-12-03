"""One pass over a DataLoader, for training or evaluation."""
import numpy as np
import torch

from .metrics import confusion_matrix, summarize


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None, amp=True):
    training = optimizer is not None
    model.train(training)
    use_amp = amp and device.type == "cuda"
    total, count, ys, probs, idx = 0.0, 0, [], [], []
    for x, y, i in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= before:
                scheduler.step()
        total += loss.item() * len(y)
        count += len(y)
        ys.append(y.cpu().numpy())
        probs.append(torch.softmax(logits.detach().float(), 1).cpu().numpy())
        idx.append(i.numpy())
    order = np.argsort(np.concatenate(idx))
    y_true, p = np.concatenate(ys)[order], np.concatenate(probs)[order]
    stats = summarize(confusion_matrix(y_true, p.argmax(1)))
    stats["loss"] = total / count
    return stats, y_true, p
