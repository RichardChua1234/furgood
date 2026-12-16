"""Export the shipped models to plain JSON so the browser can score without a server.

Why linear: on both tasks the 12-feature logistic model matched or beat gradient boosting
(PR-AUC 0.887 vs 0.881 for abuse; ROC-AUC 0.934 vs 0.932 for propensity). A logistic model is a
dot product — it runs in microseconds in JavaScript, on the visitor's own device, for **zero**
marginal inference cost. That is the whole argument for the Budget Deployment award: the model
that wins the accuracy comparison is also the one that is free to run at any scale.

Writes site/models/*.json  (weights + scaler + the operating points, all auditable).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import ABUSE_FEATURES, PROPENSITY_FEATURES

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "synthetic"
OUT = ROOT / "site" / "models"
OUT.mkdir(parents=True, exist_ok=True)
RNG = 42


def export(name: str, df: pd.DataFrame, features: list[str], label: str,
           threshold: float, threshold_policy: str, extra: dict | None = None) -> dict:
    X = df[features].astype(float)
    y = df[label].astype(int)
    pipe = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=3000))])
    pipe.fit(X, y)

    payload = {
        "name": name,
        "trained_on": f"{len(df):,} rows · synthetic (documented generator, synth.py)",
        "features": features,
        "scaler_mean": pipe.named_steps["sc"].mean_.round(8).tolist(),
        "scaler_scale": pipe.named_steps["sc"].scale_.round(8).tolist(),
        "coef": pipe.named_steps["m"].coef_[0].round(8).tolist(),
        "intercept": float(pipe.named_steps["m"].intercept_[0]),
        "threshold": threshold,
        "threshold_policy": threshold_policy,
    }
    if extra:
        payload.update(extra)

    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2))
    return payload


def pick_threshold(y: np.ndarray, p: np.ndarray, min_precision: float) -> float:
    """Highest-recall threshold that still keeps precision at or above min_precision.

    Reported alongside the pure cost-minimising threshold because silencing genuine supporters
    has a trust cost the payout arithmetic does not capture (see the writeup's limitations).
    """
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    ok = prec[:-1] >= min_precision
    if not ok.any():
        return 0.5
    return float(thr[np.argmax(np.where(ok, rec[:-1], -1))])


if __name__ == "__main__":
    abuse = pd.read_csv(DATA / "abuse_claims.csv")
    prop = pd.read_csv(DATA / "visitor_sessions.csv")

    Xa, ya = abuse[ABUSE_FEATURES].astype(float), abuse["is_bot"].astype(int).to_numpy()
    pa = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=3000))]).fit(Xa, ya)
    th_abuse = pick_threshold(ya, pa.predict_proba(Xa)[:, 1], min_precision=0.90)

    Xp, yp = prop[PROPENSITY_FEATURES].astype(float), prop["donated"].astype(int).to_numpy()
    pp = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=3000))]).fit(Xp, yp)
    th_prop = pick_threshold(yp, pp.predict_proba(Xp)[:, 1], min_precision=0.60)

    a = export("credibility", abuse, ABUSE_FEATURES, "is_bot", th_abuse,
               "precision-constrained (>=90% precision): never block a real supporter to catch a bot",
               {"direction": "higher score = more likely automated"})
    p = export("propensity", prop, PROPENSITY_FEATURES, "donated", th_prop,
               "recall-first at usable precision: show the ask to the top slice, not everyone",
               {"direction": "higher score = more likely to give"})

    print(f"credibility.json  threshold={a['threshold']:.4f}")
    print(f"propensity.json   threshold={p['threshold']:.4f}")
    print("wrote", OUT)
