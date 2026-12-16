"""Appeal model, take 2 — the flags are useless, so use the pixels.

Finding from the first attempt (train_appeal.py, keep it in the record): the 12 published
composition flags explain essentially **none** of Pawpularity variance
(R² ≈ 0.00, Spearman 0.02, top-decile uplift 3%). That is consistent with the published
Pawpularity results — the competition was won on image models, and the metadata flags are a
description of a photo, not a predictor of how people react to it.

So this script derives cheap, *client-side computable* image features with nothing but NumPy and
Pillow (no torch, no GPU, no API): the same operations a browser can do on a canvas. If a linear
head over those features beats the flags, we have a genuinely free appeal model that runs on the
visitor's device.

Features per photo, all from a 64x64 RGB downscale:
  brightness, contrast, saturation, colourfulness, edge energy (sharpness proxy),
  centre-brightness ratio, subject-fill proxy (how much of the frame differs from the border),
  warm ratio, green/magenta bias, blue/yellow bias, aspect ratio, plus 16 luminance-histogram bins.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "petfinder-pawpularity-score"
ART = ROOT / "artifacts"
OUT = ROOT / "site" / "models"
CACHE = ROOT / "data" / "features"
CACHE.mkdir(parents=True, exist_ok=True)
RNG = 42
SIZE = 64

FEATURE_NAMES = [
    "brightness", "contrast", "saturation", "colourfulness", "edge_energy",
    "centre_brightness", "subject_fill", "warm_ratio", "green_magenta", "blue_yellow",
    "aspect", "bright_frac", "dark_frac",
] + [f"lum_hist_{i}" for i in range(16)]


def features_for(path: pathlib.Path) -> list[float]:
    with Image.open(path) as im:
        w, h = im.size
        small = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    edge = float((gx + gy) / 2)

    cx, cy = SIZE // 4, SIZE // 4
    centre = float(lum[cy:SIZE - cy, cx:SIZE - cx].mean())
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    subject_fill = float(np.mean(np.abs(lum - border.mean()) > 0.12))

    mx = a.max(axis=2); mn = a.min(axis=2)
    sat = float((mx - mn).mean())
    colourfulness = float((np.abs(r - g) + np.abs(g - b) + np.abs(b - r)).mean() / 3)
    warm = float(np.mean((r > g) & (r > b)))

    hist, _ = np.histogram(lum, bins=16, range=(0, 1), density=True)
    return [
        float(lum.mean()), float(lum.std()), sat, colourfulness, edge,
        centre, subject_fill, warm,
        float(r.mean() - g.mean()), float(b.mean() - (r.mean() + g.mean()) / 2),
        float(w / h), float((lum > 0.7).mean()), float((lum < 0.25).mean()),
        *[float(v) for v in hist],
    ]


def build_cache(df: pd.DataFrame, folder: pathlib.Path) -> pd.DataFrame:
    cache = CACHE / f"image_features_{SIZE}.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["X"]) == len(df):
            print(f"using cached features {z['X'].shape} from {cache.name}")
            return pd.DataFrame(z["X"], columns=FEATURE_NAMES)
    rows = []
    for i, pid in enumerate(df["Id"]):
        rows.append(features_for(folder / f"{pid}.jpg"))
        if (i + 1) % 1000 == 0:
            print(f"  {i+1:,}/{len(df):,} photos")
    X = np.asarray(rows, dtype=np.float32)
    np.savez_compressed(cache, X=X)
    print("features:", X.shape, "->", cache)
    return pd.DataFrame(X, columns=FEATURE_NAMES)


def spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def main() -> dict:
    df = pd.read_csv(RAW / "train.csv")
    y = df["Pawpularity"].astype(float).to_numpy()
    X = build_cache(df, RAW / "train")

    # how do the flags compare, for the record?
    flags = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
             "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
    Xf = df[flags].astype(float)

    kf = KFold(5, shuffle=True, random_state=RNG)
    results: dict = {"n_rows": int(len(df)), "target_mean": float(y.mean()), "models": {}}

    base = np.full_like(y, y.mean())
    results["models"]["baseline_mean"] = {
        "r2": 0.0, "mae": float(mean_absolute_error(y, base)), "spearman": 0.0,
        "top_decile_pawpularity": float(y.mean()), "features": "none"}

    for name, Xm, model in [
        ("flags_only_linear", Xf, Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])),
        ("imagefeat_linear", X, Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])),
        ("imagefeat_hgb", X, HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                           random_state=RNG)),
    ]:
        pred = cross_val_predict(model, Xm, y, cv=kf)
        order = np.argsort(pred)[::-1]
        top = order[: len(y) // 10]
        results["models"][name] = {
            "n_features": int(Xm.shape[1]),
            "r2": float(r2_score(y, pred)),
            "mae": float(mean_absolute_error(y, pred)),
            "spearman": spearman(pred, y),
            "top_decile_pawpularity": float(y[top].mean()),
            "top_decile_lift_vs_random_pct": float(100 * (y[top].mean() / y.mean() - 1)),
            "fitted_on": "5-fold cross-validated predictions",
        }
        print(f"{name:20s} R2 {results['models'][name]['r2']:+.4f} | "
              f"MAE {results['models'][name]['mae']:.3f} | "
              f"spearman {results['models'][name]['spearman']:.4f} | "
              f"top-decile uplift {results['models'][name]['top_decile_lift_vs_random_pct']:+.1f}%")

    (ART / "appeal_metrics_v2.json").write_text(json.dumps(results, indent=2))

    best = max(results["models"].items(),
               key=lambda kv: kv[1]["spearman"] if kv[0] != "baseline_mean" else -9)
    if best[0].startswith("imagefeat") and best[1]["spearman"] > 0.15:
        m = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]).fit(X, y)
        (OUT / "appeal.json").write_text(json.dumps({
            "name": "appeal",
            "trained_on": f"{len(df):,} real Pawpularity photos; browser-computable image features",
            "features": FEATURE_NAMES,
            "scaler_mean": [round(float(v), 8) for v in m.named_steps["sc"].mean_],
            "scaler_scale": [round(float(v), 8) for v in m.named_steps["sc"].scale_],
            "coef": [round(float(c), 8) for c in m.named_steps["m"].coef_],
            "intercept": float(m.named_steps["m"].intercept_),
            "output": "predicted Pawpularity 0-100",
            "threshold": float(np.median(y)),
            "threshold_policy": "feature photos above median predicted appeal",
            "validation": results["models"][best[0]],
        }, indent=2))
        print(f"\nshipped appeal.json using {best[0]} (spearman {best[1]['spearman']:.3f})")
    else:
        print("\nNOT shipping an appeal model: image features did not clear the bar either.")
    return results


if __name__ == "__main__":
    main()
