"""Documented synthetic data generator for the Fur Good system.

WHY SYNTHETIC: the competition explicitly permits "documented synthetic transaction logs for
testing checkout and sponsor flows", and we may not scrape PetFinder.my or copy live listings.
This generator is the ground truth for our local development and for the demo's sandbox flow.

The generative process below is deliberately transparent: every feature has an explicit
relationship to the latent labels, so that (a) the models have something real to learn and
(b) the error analysis in our notebook can compare learned importances against the true
data-generating coefficients. Real starter data (petfinder-adoption-prediction,
petfinder-pawpularity-score) is used for the photo-appeal model in P1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---- true (data-generating) coefficients: used for honest error analysis, not for training ----
ABUSE_COEF = {
    "events_last_24h": 0.42,
    "distinct_devices": 0.35,
    "actions_per_minute": 0.55,
    "ua_is_headless": 2.10,
    "fingerprint_entropy": -0.90,
    "account_age_days": -1.60,
    "time_since_signup_s": -0.85,
    "captcha_solved_ms": -0.30,
    "invite_accept_rate": -1.10,
    "similar_text_ratio": 1.30,
    "referral_chain_depth": 0.60,
    "night_hours_ratio": 0.35,
}

PROPENSITY_COEF = {
    "pages_viewed": 0.55,
    "seconds_on_page": 0.48,
    "viewed_pet_profile": 1.25,
    "returning_visitor": 1.05,
    "prior_donations": 1.80,
    "appeal_score_of_pet": 0.90,
    "referral_social": 0.45,
    "referral_email": 0.70,
    "is_mobile": -0.15,
    "hour_of_day_evening": 0.30,
    "story_read_to_end": 1.10,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_abuse(n: int = 40_000, seed: int = 7) -> pd.DataFrame:
    """Community-action claims, labelled bot / human."""
    rng = np.random.default_rng(seed)

    is_bot = rng.random(n) < 0.12

    df = pd.DataFrame(
        {
            "events_last_24h": rng.poisson(np.where(is_bot, 22, 3)).clip(0, 200),
            "distinct_devices": rng.poisson(np.where(is_bot, 6, 1)).clip(1, 40),
            "actions_per_minute": rng.gamma(2.0, np.where(is_bot, 6.0, 0.6)).clip(0, 80),
            "ua_is_headless": rng.random(n) < np.where(is_bot, 0.55, 0.02),
            "fingerprint_entropy": rng.normal(np.where(is_bot, 1.5, 6.0), 1.2).clip(0, 9),
            "account_age_days": rng.gamma(1.3, np.where(is_bot, 0.8, 40)).clip(0, 2000),
            "time_since_signup_s": rng.gamma(1.2, np.where(is_bot, 6, 4000)).clip(0, 10**7),
            "captcha_solved_ms": rng.gamma(2.0, np.where(is_bot, 60, 900)).clip(20, 20000),
            "invite_accept_rate": rng.beta(np.where(is_bot, 1.2, 3.5), 3.0),
            "similar_text_ratio": rng.beta(np.where(is_bot, 3.0, 1.1), np.where(is_bot, 1.2, 4.0)),
            "referral_chain_depth": rng.poisson(np.where(is_bot, 4, 1)).clip(0, 25),
            "night_hours_ratio": rng.beta(np.where(is_bot, 2.5, 1.5), 2.2),
        }
    )

    # standardised linear score + noise -> labels are a *noisy* function of the features,
    # so no model can trivially hit 100% (which would signal leakage).
    z = np.zeros(n)
    for col, w in ABUSE_COEF.items():
        v = df[col].astype(float).to_numpy()
        if col == "ua_is_headless":
            z += w * v
        else:
            sd = v.std() or 1.0
            z += w * (v - v.mean()) / sd
    p = _sigmoid(z - 1.2)

    df["is_bot"] = rng.random(n) < p
    df["abuse_claim_id"] = [f"AC-{i:06d}" for i in range(n)]
    return df


def generate_propensity(n: int = 60_000, seed: int = 11) -> pd.DataFrame:
    """Anonymous visitor sessions, labelled donated / not, with a simulated amount."""
    rng = np.random.default_rng(seed)

    engaged = rng.random(n) < 0.35

    df = pd.DataFrame(
        {
            "pages_viewed": rng.poisson(np.where(engaged, 6, 2)).clip(1, 60),
            "seconds_on_page": rng.gamma(2.0, np.where(engaged, 45, 12)).clip(1, 3600),
            "viewed_pet_profile": rng.random(n) < np.where(engaged, 0.75, 0.25),
            "returning_visitor": rng.random(n) < np.where(engaged, 0.40, 0.08),
            "prior_donations": rng.poisson(np.where(engaged, 0.7, 0.08)).clip(0, 20),
            "appeal_score_of_pet": rng.beta(2.4, 2.0, n),
            "referral_social": rng.random(n) < 0.30,
            "referral_email": rng.random(n) < 0.12,
            "is_mobile": rng.random(n) < 0.62,
            "hour_of_day_evening": rng.random(n) < 0.42,
            "story_read_to_end": rng.random(n) < np.where(engaged, 0.45, 0.05),
        }
    )

    z = np.zeros(n)
    for col, w in PROPENSITY_COEF.items():
        v = df[col].astype(float).to_numpy()
        if v.dtype == bool or set(np.unique(v)) <= {0.0, 1.0}:
            z += w * v
        else:
            sd = v.std() or 1.0
            z += w * (v - v.mean()) / sd

    p = _sigmoid(z - 2.3)
    donated = rng.random(n) < p
    # gift size: heavier tail for people with donation history; log-normal like real giving
    base = np.where(df["prior_donations"].to_numpy() > 0, 18.0, 9.0)
    amount = rng.lognormal(np.log(base), 0.7, n)
    df["donated"] = donated
    df["amount_usd"] = np.where(donated, np.round(amount, 2), 0.0)
    df["session_id"] = [f"S-{i:06d}" for i in range(n)]
    return df


if __name__ == "__main__":
    import pathlib

    out = pathlib.Path(__file__).resolve().parents[2] / "data" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    abuse = generate_abuse()
    prop = generate_propensity()
    abuse.to_csv(out / "abuse_claims.csv", index=False)
    prop.to_csv(out / "visitor_sessions.csv", index=False)
    print(f"abuse_claims.csv     rows={len(abuse):,} bot_rate={abuse.is_bot.mean():.3f}")
    print(f"visitor_sessions.csv rows={len(prop):,} donate_rate={prop.donated.mean():.3f} "
          f"total_usd={prop.amount_usd.sum():,.0f}")
