"""Export what the browser Photo Coach needs: thresholds, the validated-measurement list, and a
real sample photo.

The coach itself runs client-side like the rest of the demo — the visitor's browser draws the image
to a canvas and computes the same arithmetic NumPy computes here. This script ships only the
*thresholds* (percentiles of the real 9,912-photo corpus, so they self-calibrate), the list of
measurements that **passed the controlled ground-truth gate**, and one real sample photo. It also
records the Python measurements of that photo so the browser can print its own numbers beside them.

Reads `artifacts/photo_coach.json`, so `python -m furgood.photo_coach` must have run first.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]   # tools/ -> repo root
sys.path.insert(0, str(ROOT / "src"))

from furgood.photo_coach import MEASURED, PCT, RAW, SIZE, measure  # noqa: E402

RESULTS = ROOT / "artifacts" / "photo_coach.json"
CACHE = ROOT / "data" / "features" / f"image_features_{SIZE}.npz"
SITE = ROOT / "site"
OUT = SITE / "models" / "coach.json"
IMG = SITE / "img"


def main() -> None:
    if not RESULTS.exists():
        raise SystemExit("run `python -m furgood.photo_coach` first — artifacts/photo_coach.json missing")
    res = json.loads(RESULTS.read_text())
    validated = res["measurements_validated"]
    dropped = res.get("measurements_dropped", [])
    thresholds = res["thresholds"]

    z = np.load(CACHE)
    df = pd.DataFrame(z["X"], columns=MEASURED)
    df.insert(0, "Id", [str(i) for i in pd.read_csv(RAW / "train.csv")["Id"]])

    # pick a real photo that needs at least one fix among the VALIDATED measurements, so the demo
    # exercises the advice the gate actually approved
    below = np.zeros(len(df), dtype=bool)
    for m in validated:
        below |= (df[m] < thresholds[m]).to_numpy()
    candidates = df[below]
    pick = candidates.iloc[int(len(candidates) * 0.42)] if len(candidates) else df.iloc[0]
    sample_id = str(pick["Id"])

    IMG.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RAW / "train" / f"{sample_id}.jpg", IMG / "coach_sample.jpg")

    from PIL import Image
    with Image.open(IMG / "coach_sample.jpg") as im:
        fresh = measure(im)

    payload = {
        "corpus": {"photos": int(res["photos"]),
                   "source": "PetFinder.my Pawpularity (real shelter photos)"},
        "photos": int(res["photos"]),
        "resolution": SIZE,
        "measured": MEASURED,
        "measurements_validated": validated,
        "measurements_dropped": dropped,
        "thresholds": thresholds,
        "percentiles_used": PCT,
        "sample": {"id": sample_id, "image": "img/coach_sample.jpg",
                   "python_measurements": {m: round(float(fresh[m]), 6) for m in MEASURED}},
        "claims": {
            "makes": ["measurements of the photograph", "an actionable fix list"],
            "does_not_make": ["any prediction of appeal, likes or adoption speed"],
            "why": ("An appeal model was trained on the same real photos and failed honestly: "
                    "R2 <= 0 for both the 12 published flags and 29 cheap pixel features. "
                    "So the product measures, and refuses to predict."),
        },
        "validated_by": ("controlled degradation test - one driver at a time (Gaussian blur, "
                         "exposure shift, subject scaled down, subject moved off-centre). Only "
                         "measurements that recover the known ordering are allowed to give advice."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")
    print(f"validated: {validated}")
    print(f"dropped:   {dropped}")
    print(f"sample:    {sample_id} -> {IMG / 'coach_sample.jpg'}")
    print("thresholds:", json.dumps(thresholds, indent=2))
    print("sample python measurements:",
          json.dumps(payload["sample"]["python_measurements"], indent=2))


if __name__ == "__main__":
    main()
