"""Synthetic UAV-like image degradations on float RGB arrays in [0, 1], shape (H, W, 3).

TRAIN_TYPES may be used for augmentation. HELD_OUT types are only used for testing.
Severity is a number from 1 (mild) to 3 (strong).
These are simple simulations, not measurements of real UAV cameras.
"""
import io
import zlib

import numpy as np
from PIL import Image

TRAIN_TYPES = ["motion_blur", "gaussian_noise", "low_light", "jpeg"]
HELD_OUT = ["fog", "low_resolution"]


def _level(values, severity):
    return float(np.interp(severity, [1, 2, 3], values))


def _to_pil(x):
    return Image.fromarray((x * 255 + 0.5).astype(np.uint8))


def _from_pil(im):
    return np.asarray(im, dtype=np.float32) / 255.0


def gaussian_noise(x, severity, rng):
    sigma = _level([0.04, 0.08, 0.12], severity)
    return x + rng.normal(0.0, sigma, x.shape).astype(np.float32)


def motion_blur(x, severity, rng):
    length = int(round(_level([5, 9, 13], severity))) | 1
    angle = rng.uniform(0, np.pi)
    half = length // 2
    padded = np.pad(x, ((half, half), (half, half), (0, 0)), mode="reflect")
    out = np.zeros_like(x)
    h, w = x.shape[:2]
    for t in range(-half, half + 1):
        dy, dx = int(round(t * np.sin(angle))), int(round(t * np.cos(angle)))
        out += padded[half + dy:half + dy + h, half + dx:half + dx + w]
    return out / length


def low_light(x, severity, rng):
    gain = _level([0.6, 0.4, 0.25], severity)
    gamma = _level([1.2, 1.4, 1.6], severity)
    return np.power(x, gamma) * gain


def jpeg(x, severity, rng):
    buf = io.BytesIO()
    _to_pil(x).save(buf, "JPEG", quality=int(round(_level([40, 20, 10], severity))))
    buf.seek(0)
    return _from_pil(Image.open(buf).convert("RGB"))


def fog(x, severity, rng):
    h, w = x.shape[:2]
    coarse = rng.uniform(0.6, 1.4, (6, 6)).astype(np.float32)
    field = np.asarray(Image.fromarray(coarse).resize((w, h), Image.BICUBIC), np.float32)
    t = np.clip(_level([0.3, 0.45, 0.6], severity) * field, 0, 0.9)[..., None]
    return x * (1 - t) + 0.9 * t


def low_resolution(x, severity, rng):
    factor = _level([2, 3, 4], severity)
    h, w = x.shape[:2]
    small = _to_pil(x).resize((max(1, int(w / factor)), max(1, int(h / factor))), Image.BILINEAR)
    return _from_pil(small.resize((w, h), Image.BILINEAR))


FUNCTIONS = {f.__name__: f for f in (gaussian_noise, motion_blur, low_light, jpeg, fog, low_resolution)}


def apply(x, name, severity, rng):
    return np.clip(FUNCTIONS[name](x, severity, rng), 0.0, 1.0).astype(np.float32)


def apply_fixed(x, name, severity, key, base_seed=1234):
    """Same corrupted pixels for a given image on every run and for every model."""
    seed = zlib.crc32(f"{base_seed}|{key}|{name}|{severity}".encode())
    return apply(x, name, severity, np.random.default_rng(seed))
