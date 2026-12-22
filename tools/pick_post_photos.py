"""Pick real shelter photos from the permitted competition data for the LinkedIn card.

Chosen for: pet only (no people), eyes on camera, sharp, uncluttered — and spread across the
pawpularity ranking so the card shows variety rather than the three best-scoring near-duplicates.
"""
from __future__ import annotations

import pathlib
import shutil

import pandas as pd

RAW = pathlib.Path("/opt/data/kaggle-aifurgood/data/raw/petfinder-pawpularity-score")
OUT = pathlib.Path("/opt/data/linkedin_furgood")

df = pd.read_csv(RAW / "train.csv")
mask = ((df["Human"] == 0) & (df["Eyes"] == 1) & (df["Face"] == 1) & (df["Blur"] == 0)
        & (df["Info"] == 0) & (df["Occlusion"] == 0) & (df["Subject Focus"] == 1))
cand = df[mask].sort_values("Pawpularity", ascending=False).reset_index(drop=True)
print(f"candidates: {len(cand)}")

OUT.mkdir(parents=True, exist_ok=True)
pick_at = [7, int(len(cand) * 0.18), int(len(cand) * 0.42), int(len(cand) * 0.66)]
for i, idx in enumerate(pick_at, 1):
    r = cand.iloc[idx]
    dst = OUT / f"pet{i}.jpg"
    shutil.copyfile(RAW / "train" / f"{r.Id}.jpg", dst)
    print(f"pet{i}: {r.Id}  pawpularity={r.Pawpularity}  {dst.stat().st_size // 1024} KB")
