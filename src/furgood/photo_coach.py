"""Photo Coach — measurement validation (v2) and the per-photo fix list.

WHY v2 EXISTS
-------------
v1 measured everything on a 64x64 thumbnail and the honesty gate validated only 2 of 6
measurements. Diagnosing the failures produced two genuine findings:

  1. SHARPNESS IS INVISIBLE AT 64x64. Downscaling to 64x64 removes the high spatial frequencies
     that blur destroys, so edge energy was flat across blur sigma 0..4 (rho ~ 0.0). A sharpness
     fix computed that way is worthless -- and it is the most useful thing a coach could say.
     v2 measures at 192x192, where blur survives.

  2. THE v1 DRIVER DID NOT TEST THE CLAIM. It varied a "centre crop", which re-normalises the
     frame, so "how much of the frame the animal fills" barely moved. v2 tests each claim with the
     transformation that claim is actually about:
        "animal is small in frame"  -> paste the photo smaller on the same canvas
        "subject is off-centre"     -> translate the pasted subject off-centre
        "photo is soft"             -> Gaussian blur
        "photo is underexposed"     -> exposure shift

THE GATE
--------
A measurement earns a place in the fix list only if it recovers the known ordering of the
degradation its own advice is about: |Spearman| > 0.5 with the correct sign. Measurements that
fail are dropped from the product, not reported. The shipped Pawpularity flags appear only as a
corroboration column, because they are noisy and inconsistently applied.

WHY A COACH AT ALL
------------------
An appeal model was trained on the same real photos and failed honestly (R2 <= 0 for both the 12
published flags and 29 cheap pixel features). So the product does not predict how a photo will be
received. It measures the photograph, which is verifiable, and says what to fix.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "petfinder-pawpularity-score"
TRAIN = RAW / "train.csv"
CACHE = ROOT / "data" / "features"
OUT = ROOT / "artifacts" / "photo_coach.json"
RNG = 42
SIZE = 192          # v2: high enough that blur is measurable (v1 used 64 and could not see it)

MEASURED = ["edge_energy", "contrast", "brightness", "dark_frac", "subject_fill",
            "centre_brightness"]
PCT = {"edge_energy": 25, "contrast": 20, "brightness": 20, "dark_frac": 20,
       "subject_fill": 25, "centre_brightness": 25}

# measurement -> (driver, expected sign): the transformation its own advice is about
GATE = {
    "edge_energy": ("blur_sigma", -1),
    "contrast": ("blur_sigma", -1),
    "brightness": ("exposure_ev", +1),
    "dark_frac": ("exposure_ev", -1),
    "subject_fill": ("subject_scale", +1),
    "centre_brightness": ("subject_offset", -1),
}
DRIVERS = {
    "blur_sigma": [0.0, 1.0, 2.0, 4.0],
    "exposure_ev": [-1.0, -0.5, 0.0],
    "subject_scale": [70, 85, 100],
    "subject_offset": [0, 15, 30],
}
CROSSCHECK = {"edge_energy": ["Blur"], "contrast": ["Blur", "Info"],
              "brightness": ["Info", "Occlusion"], "dark_frac": ["Info", "Occlusion"],
              "subject_fill": ["Subject Focus", "Near"], "centre_brightness": ["Subject Focus"]}
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
         "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]


# --------------------------------------------------------------------------- measurement
def measure(im: Image.Image) -> dict:
    """The measurements a browser canvas can make, at SIZE x SIZE."""
    small = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    edge = float((np.abs(np.diff(lum, axis=1)).mean() + np.abs(np.diff(lum, axis=0)).mean()) / 2)
    q = SIZE // 4
    centre = float(lum[q:SIZE - q, q:SIZE - q].mean())
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    fill = float(np.mean(np.abs(lum - border.mean()) > 0.12))
    return {"edge_energy": edge, "contrast": float(lum.std()), "brightness": float(lum.mean()),
            "dark_frac": float((lum < 0.25).mean()), "subject_fill": fill,
            "centre_brightness": centre}


# --------------------------------------------------------------------------- degradations
def _rebuild(im: Image.Image, scale: int = 100, offset: int = 0) -> Image.Image:
    """Paste the photo onto a same-size canvas at `scale`%, translated `offset`% off-centre.

    This is literally what "the animal is small in frame" and "the subject sits off-centre" mean,
    so it is the right way to test the measurements that make those two claims.
    """
    w, h = im.size
    if scale == 100 and offset == 0:
        return im
    small = im.resize((max(8, int(w * scale / 100)), max(8, int(h * scale / 100))), Image.BILINEAR)
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    x = (w - small.width) // 2 + int(w * offset / 100)
    y = (h - small.height) // 2
    canvas.paste(small, (max(0, min(w - small.width, x)), max(0, min(h - small.height, y))))
    return canvas


def degrade(im: Image.Image, driver: str, level) -> Image.Image:
    if driver == "blur_sigma":
        return im if level == 0 else im.filter(ImageFilter.GaussianBlur(level))
    if driver == "exposure_ev":
        return im if level == 0 else ImageEnhance.Brightness(im).enhance(2.0 ** level)
    if driver == "subject_scale":
        return _rebuild(im, scale=int(level))
    if driver == "subject_offset":
        return _rebuild(im, offset=int(level))
    raise ValueError(driver)


def controlled_ground_truth(ids: list[str], folder: pathlib.Path, n: int = 200) -> pd.DataFrame:
    """One driver varied at a time from the untouched photo, so no measurement is confounded."""
    rng = np.random.default_rng(RNG)
    sample = rng.choice(ids, size=min(n, len(ids)), replace=False)
    rows = []
    for pid in sample:
        try:
            im = Image.open(folder / f"{pid}.jpg")
        except FileNotFoundError:
            continue
        base = im.convert("RGB")
        rows.append({"Id": pid, **{k: 0 for k in DRIVERS}, **measure(base)})
        for driver, levels in DRIVERS.items():
            for lv in levels:
                if lv == 0:
                    continue
                rows.append({"Id": pid, **{k: 0 for k in DRIVERS},
                             driver: lv, **measure(degrade(base, driver, lv))})
        im.close()
    df = pd.DataFrame(rows)
    print(f"  controlled variants measured: {len(df):,} from {len(sample)} real photos")
    return df


def gate_results(gt: pd.DataFrame) -> list[dict]:
    """Does the measurement recover the KNOWN ordering of the degradation, photo by photo?

    Correlating every variant pooled together mixes two different sources of variation — which
    photo it is, and how degraded it is — and the first one dominates, dragging rho toward zero.
    The honest test holds the photo fixed: for each photo, correlate its own variants against the
    known level, then average. Both numbers are reported so the difference is visible.
    """
    out = []
    for feat, (driver, sign) in GATE.items():
        v = gt[gt[driver].notna() & (gt[driver] != 0)]
        if len(v) < 10:
            continue
        pooled, _ = spearmanr(v[driver], v[feat])
        per_photo = []
        for _, g in v.groupby("Id"):
            if g[driver].nunique() > 1:
                if g[feat].nunique() == 1:
                    # the measurement did not move at all across the known levels: a flat
                    # response, which is a clean zero, not an undefined one
                    per_photo.append(0.0)
                    continue
                r, _ = spearmanr(g[driver], g[feat])
                if not np.isnan(r):
                    per_photo.append(float(r))
        mean_rho = float(np.mean(per_photo)) if per_photo else float("nan")
        strong = v[driver] == v[driver].max()
        neutral = gt[(gt["Id"].isin(v["Id"])) & (gt[driver].fillna(0) == 0)]
        eff = (float(v[strong][feat].mean() / neutral[feat].mean() - 1) * 100
               if len(neutral) else float("nan"))
        ok = (sign > 0 and mean_rho > 0.5) or (sign < 0 and mean_rho < -0.5)
        out.append({"measurement": feat, "driven_by": driver, "expected_sign": sign,
                    "per_photo_mean_spearman": round(mean_rho, 4),
                    "pooled_spearman": round(float(pooled), 4),
                    "pct_change_at_strongest_level": round(eff, 2) if eff == eff else None,
                    "n_photos": len(per_photo), "n_variants": int(len(v)),
                    "passes_gate": bool(ok)})
    return out


def crosscheck(df: pd.DataFrame) -> list[dict]:
    out = []
    for feat, flags in CROSSCHECK.items():
        for flag in flags:
            rho, _ = spearmanr(df[feat], df[flag])
            out.append({"measurement": feat, "flag": flag, "spearman": round(float(rho), 4)})
    return out


# --------------------------------------------------------------------------- corpus + checklist
def corpus_features(csv: pd.DataFrame, folder: pathlib.Path) -> pd.DataFrame:
    cache = CACHE / f"image_features_{SIZE}.npz"
    if cache.exists():
        X = np.load(cache)["X"]
        if len(X) == len(csv):
            print(f"  using cached {SIZE}px features {X.shape}")
            return pd.DataFrame(X, columns=MEASURED)
    rows = []
    for i, pid in enumerate(csv["Id"]):
        with Image.open(folder / f"{pid}.jpg") as im:
            rows.append(measure(im))
        if (i + 1) % 2000 == 0:
            print(f"  {i+1:,}/{len(csv):,} photos")
    X = pd.DataFrame(rows, columns=MEASURED)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X.to_numpy(dtype=np.float32))
    print(f"  measured {len(X):,} real photos at {SIZE}px -> {cache.name}")
    return X


def checklist(df: pd.DataFrame, thresholds: dict, validated: list[str]) -> pd.DataFrame:
    """Advice is emitted ONLY for measurements that cleared the gate -- same rule as the browser."""
    issues = []
    for _, r in df.iterrows():
        it = []
        if "edge_energy" in validated and r["edge_energy"] < thresholds["edge_energy"]:
            it.append("Looks soft - use a sharper frame or steady the camera")
        if "contrast" in validated and r["contrast"] < thresholds["contrast"]:
            it.append("Flat lighting - add a side light for depth")
        if "brightness" in validated and r["brightness"] < thresholds["brightness"]:
            it.append("Underexposed - shoot near a window or lift exposure")
        if "subject_fill" in validated and r["subject_fill"] < thresholds["subject_fill"]:
            it.append("Animal is small in frame - move closer so it fills the photo")
        if "centre_brightness" in validated and r["centre_brightness"] < thresholds["centre_brightness"]:
            it.append("Subject sits away from the bright centre - reframe onto the animal")
        issues.append(it)
    out = pd.DataFrame({"Id": df["Id"].to_numpy(), "issues": issues})
    out["n_issues"] = out["issues"].apply(len)
    out["score"] = (100 - 16 * out["n_issues"]).clip(lower=20)
    return out


def main() -> dict:
    csv = pd.read_csv(TRAIN)
    ids = [str(i) for i in csv["Id"]]

    print("=== A. controlled ground truth (one driver at a time) ===")
    gt = controlled_ground_truth(ids, RAW / "train", n=200)
    gate = gate_results(gt)
    for g in gate:
        print(f"  {g['measurement']:18s} vs {g['driven_by']:15s} "
              f"per-photo rho {g['per_photo_mean_spearman']:+.3f} "
              f"(pooled {g['pooled_spearman']:+.3f}) "
              f"effect at strongest level {str(g['pct_change_at_strongest_level']) + '%':>9s} "
              f"{'PASS' if g['passes_gate'] else 'FAIL'}  (n={g['n_photos']} photos)")
    validated = [g["measurement"] for g in gate if g["passes_gate"]]
    dropped = [g["measurement"] for g in gate if not g["passes_gate"]]
    print(f"  gate: {len(validated)}/{len(gate)} validated | validated={validated} "
          f"| dropped={dropped}")

    print(f"\n=== B. corpus features at {SIZE}px ===")
    feats = corpus_features(csv, RAW / "train")
    feats.insert(0, "Id", ids)
    thresholds = {m: round(float(np.nanpercentile(feats[m], PCT[m])), 6) for m in MEASURED}
    print("  floors:", json.dumps(thresholds))

    joined = feats.merge(csv[["Id"] + FLAGS], on="Id", how="inner")
    cc = crosscheck(joined)
    worst = max(abs(c["spearman"]) for c in cc)

    print("\n=== C. corroboration against the shipped human labels ===")
    for c in sorted(cc, key=lambda d: -abs(d["spearman"]))[:4]:
        print(f"  {c['measurement']:18s} vs {c['flag']:14s} rho {c['spearman']:+.3f}")
    print(f"  max |rho| = {worst:.3f} -> the flags agree with almost nothing, so they are a "
          f"corroboration column, never the gate")

    chk = checklist(feats, thresholds, validated)
    dist = {str(k): int(v) for k, v in chk["n_issues"].value_counts().sort_index().items()}
    pct_fix = float(100 * (chk["n_issues"] > 0).mean())
    print("\n=== D. checklist ===")
    print(f"  issues per photo: {dist}")
    print(f"  photos needing a fix: {(chk['n_issues'] > 0).sum():,} ({pct_fix:.1f}%)  "
          f"mean score {chk['score'].mean():.1f}/100")
    for _, r in chk[chk["n_issues"] > 0].head(3).iterrows():
        print(f"    {r.Id}  score {r.score}")
        for it in r.issues:
            print(f"      - {it}")

    result = {
        "component": "photo_coach",
        "resolution": SIZE,
        "replaces": "appeal ranker (dropped: r2 <= 0 on both flags and pixel features)",
        "v1_postmortem": {
            "measured_at": 64,
            "gate_passed": "2/6",
            "findings": [
                "sharpness is invisible at 64x64 -- downscaling removes the frequencies blur destroys",
                "the v1 crop driver re-normalised the frame and never tested the subject-fill claim",
            ],
            "fix": "measure at 192px; vary one driver at a time, each the transformation its advice is about",
        },
        "claims_it_makes": ["measurements of the photograph", "an actionable fix list"],
        "claims_it_does_not_make": ["no prediction of appeal, likes or adoption speed"],
        "ground_truth_test": gate,
        "measurements_validated": validated,
        "measurements_dropped": dropped,
        "flag_crosscheck": cc,
        "flag_crosscheck_max_abs_rho": round(float(worst), 4),
        "thresholds": thresholds,
        "percentiles_used": PCT,
        "photos": int(len(chk)),
        "issues_distribution": dist,
        "photos_with_actionable_fix": int((chk["n_issues"] > 0).sum()),
        "pct_with_actionable_fix": round(pct_fix, 2),
        "mean_score": round(float(chk["score"].mean()), 2),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")
    return result


if __name__ == "__main__":
    main()
