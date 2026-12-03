"""Dataset and DataLoader construction."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from . import corruptions
from .common import CLASSES, RAW


class AiderDataset(Dataset):
    def __init__(self, rows, mean, std, size=224, augment=False, degrade_prob=0.0, corruption=None):
        """corruption: optional (name, severity) applied deterministically (evaluation only)."""
        self.rows, self.size = rows, size
        self.augment, self.degrade_prob, self.corruption = augment, degrade_prob, corruption
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)

    def __len__(self):
        return len(self.rows)

    def _basic_augment(self, im, rng):
        """Random resized crop, horizontal flip, mild brightness/contrast jitter."""
        w, h = im.size
        if rng.random() < 0.8:
            s = np.sqrt(rng.uniform(0.7, 1.0))
            cw, ch = int(w * s), int(h * s)
            x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
        im = im.resize((self.size, self.size), Image.BILINEAR)
        x = np.asarray(im, np.float32) / 255.0
        if rng.random() < 0.5:
            x = x[:, ::-1]
        contrast, brightness = rng.uniform(0.85, 1.15), rng.uniform(-0.08, 0.08)
        return np.clip((x - x.mean()) * contrast + x.mean() + brightness, 0, 1).astype(np.float32)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(RAW / row["path"]) as handle:
            im = handle.convert("RGB")
        if self.augment:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            x = self._basic_augment(im, rng)
            if rng.random() < self.degrade_prob:
                name = corruptions.TRAIN_TYPES[rng.integers(len(corruptions.TRAIN_TYPES))]
                x = corruptions.apply(x, name, rng.uniform(1.0, 3.0), rng)
        else:
            if im.size != (self.size, self.size):
                im = im.resize((self.size, self.size), Image.BILINEAR)
            x = np.asarray(im, np.float32) / 255.0
            if self.corruption:
                x = corruptions.apply_fixed(x, *self.corruption, key=row["path"])
        x = (np.ascontiguousarray(x) - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), CLASSES.index(row["label"]), i


def make_loader(dataset, batch_size, workers, shuffle=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=generator,
                      persistent_workers=workers > 0, drop_last=shuffle)
