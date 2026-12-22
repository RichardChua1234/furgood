"""Apply one unified grade to the four pet photos so the grid reads as a curated set.

The four real shelter photos differ wildly in exposure and white balance (a bright high-key studio shot
next to a dark indoor frame). Cropping doesn't fix that; matching luminance mean and contrast does, with
a slight shared warm tint so they sit together. The transform is a clean interpolation:

    graded = (1 - s) * original + s * ((original - mean) * (TARGET_STD / std) + TARGET_MEAN)

so s = 0 leaves the photo untouched and s = 1 fully matches it to the target statistics.
"""
from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image

D = pathlib.Path("/opt/data/linkedin_furgood")
TARGET_MEAN = 132.0
TARGET_STD = 46.0
WARM_R, WARM_B = 1.035, 0.965
S = 0.85


def grade(src: pathlib.Path, out: pathlib.Path) -> dict:
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mean, std = float(lum.mean()), float(lum.std() or 1.0)
    matched = (a - mean) * (TARGET_STD / std) + TARGET_MEAN
    b = (1.0 - S) * a + S * matched
    b[..., 0] *= 1.0 + S * (WARM_R - 1.0)
    b[..., 2] *= 1.0 + S * (WARM_B - 1.0)
    b = np.clip(b, 0, 255).astype(np.uint8)
    Image.fromarray(b).save(out, quality=93)
    nl = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    return {"file": src.name, "before_mean": round(mean, 1), "before_std": round(std, 1),
            "after_mean": round(float(nl.mean()), 1), "after_std": round(float(nl.std()), 1)}


for i in range(1, 5):
    print(grade(D / f"pet{i}.jpg", D / f"pet{i}_graded.jpg"))
