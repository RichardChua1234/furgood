"""Fur Good — the working fundraising system.

One small FastAPI service that:
  * serves the static site (the gallery, the ask, the checkout),
  * gates sponsor payouts behind the credibility model,
  * records every simulated payment in a SQLite ledger,
  * reports what each shelter/rescuer would be paid out.

Deliberately boring infrastructure: one process, one SQLite file, no queue, no external API.
The models are the exported linear weights (see furgood/export_models.py) — a dot product, so
scoring 1,000 visitors costs nothing and the whole thing runs on the smallest VPS available.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import time
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
MODELS = SITE / "models"
DB = pathlib.Path(__file__).resolve().parent / "furgood.db"

# sponsor-funded micro-donation per *verified* community action (simulated)
SPONSOR_CENTS_PER_ACTION = 25
PREMIUM_PRICE_CENTS = 200  # S$2.00 pet portrait / adoption-page tool, sandbox only
DAILY_ACTION_CAP = 20      # anti-farming cap per account

app = FastAPI(title="Fur Good", version="0.3.0")


# --------------------------------------------------------------------------- ledger
def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB, timeout=10)
    con.execute(
        """CREATE TABLE IF NOT EXISTS ledger (
               id TEXT PRIMARY KEY, ts REAL, kind TEXT, account TEXT,
               cents INTEGER, beneficiary TEXT, detail TEXT)"""
    )
    return con


def record(kind: str, account: str, cents: int, beneficiary: str, detail: str) -> None:
    with db() as con:
        con.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?)",
                    (str(uuid.uuid4())[:8], time.time(), kind, account, cents, beneficiary, detail))


# --------------------------------------------------------------------------- models
def _load(name: str) -> dict:
    p = MODELS / f"{name}.json"
    if not p.exists():
        raise HTTPException(503, f"model {name} not exported yet — run `python -m furgood.export_models`")
    return json.loads(p.read_text())


def score(model: dict, features: dict) -> float:
    """Logistic dot product — the entire inference path, in ~10 lines."""
    x = np.array([float(features[f]) for f in model["features"]], dtype=float)
    mean = np.array(model["scaler_mean"], dtype=float)
    scale = np.array(model["scaler_scale"], dtype=float)
    coef = np.array(model["coef"], dtype=float)
    z = float(((x - mean) / scale) @ coef + model["intercept"])
    # cast to a native float: numpy scalars are not JSON-serialisable by the response layer
    return float(1.0 / (1.0 + np.exp(-z)))


# --------------------------------------------------------------------------- api
class ClaimRequest(BaseModel):
    account: str = Field(..., max_length=64)
    action: str = Field("share", max_length=32)
    signals: dict


class AskRequest(BaseModel):
    session: dict


class CheckoutRequest(BaseModel):
    account: str = Field(..., max_length=64)
    product: str = Field("pet_portrait", max_length=32)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "models": sorted(p.stem for p in MODELS.glob("*.json"))}


@app.post("/api/claim")
def claim(req: ClaimRequest) -> dict:
    """A community action (share / quiz / photo upload) claims a sponsor micro-donation.

    The credibility model decides whether a sponsor actually pays. Farms are caught here, not
    after the money has left.
    """
    m = _load("credibility")
    missing = [f for f in m["features"] if f not in req.signals]
    if missing:
        raise HTTPException(422, f"missing signals: {missing}")

    p_bot = score(m, req.signals)

    con = db()
    today = con.execute(
        "SELECT COUNT(*) FROM ledger WHERE account=? AND kind='sponsor_action' AND ts > ?",
        (req.account, time.time() - 86400),
    ).fetchone()[0]
    con.close()

    capped = bool(today >= DAILY_ACTION_CAP)
    accepted = bool(p_bot < m["threshold"]) and not capped

    if accepted:
        record("sponsor_action", req.account, SPONSOR_CENTS_PER_ACTION, "PetFinder.my shelter pool",
               f"{req.action} verified (p_bot={p_bot:.3f})")

    return {
        "accepted": accepted,
        "p_bot": round(p_bot, 4),
        "threshold": m["threshold"],
        "reason": ("daily action cap reached" if capped else
                   "looks automated — not billed to a sponsor" if not accepted else
                   "verified human action"),
        "paid_cents": SPONSOR_CENTS_PER_ACTION if accepted else 0,
        "actions_today": int(today) + (1 if accepted else 0),
    }


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    """Should this visitor see the donation ask? Gating asks protects the donor experience."""
    m = _load("propensity")
    missing = [f for f in m["features"] if f not in req.session]
    if missing:
        raise HTTPException(422, f"missing session features: {missing}")
    p = score(m, req.session)
    show = bool(p >= m["threshold"])
    return {
        "show_ask": show,
        "p_donate": round(p, 4),
        "threshold": m["threshold"],
        "suggested_amount_usd": 9.0 if p < 0.6 else 25.0,
        "note": "high-intent visitor" if show else "low intent — don't interrupt them",
    }


@app.post("/api/checkout")
def checkout(req: CheckoutRequest) -> dict:
    """Premium micro-tool, SANDBOX ONLY. No card is charged and no card data is accepted."""
    record("premium_sale", req.account, PREMIUM_PRICE_CENTS, "PetFinder.my shelter pool",
           f"sandbox checkout: {req.product}")
    return {
        "status": "paid (sandbox)",
        "charged_cents": PREMIUM_PRICE_CENTS,
        "currency": "SGD",
        "receipt": f"SANDBOX-{str(uuid.uuid4())[:8].upper()}",
        "notice": "Simulated payment. No real money moves; no card fields are collected or stored.",
    }


@app.get("/api/ledger")
def ledger(limit: int = 50) -> dict:
    con = db()
    rows = con.execute(
        "SELECT ts, kind, account, cents, beneficiary, detail FROM ledger ORDER BY ts DESC LIMIT ?",
        (min(limit, 500),)).fetchall()
    tot = con.execute("SELECT kind, SUM(cents), COUNT(*) FROM ledger GROUP BY kind").fetchall()
    con.close()
    return {
        "entries": [
            {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r[0])), "kind": r[1],
             "account": r[2], "amount_sgd": round(r[3] / 100, 2), "beneficiary": r[4], "detail": r[5]}
            for r in rows
        ],
        "totals": [{"kind": t[0], "amount_sgd": round((t[1] or 0) / 100, 2), "count": t[2]} for t in tot],
    }


@app.get("/api/payouts")
def payouts() -> dict:
    """What each beneficiary would receive in this period."""
    con = db()
    rows = con.execute(
        "SELECT beneficiary, SUM(cents), COUNT(*) FROM ledger WHERE cents > 0 GROUP BY beneficiary"
    ).fetchall()
    con.close()
    total = sum(r[1] or 0 for r in rows)
    return {
        "period": "current",
        "beneficiaries": [
            {"name": r[0], "amount_sgd": round((r[1] or 0) / 100, 2), "contributions": r[2],
             "share_pct": round(100 * (r[1] or 0) / max(1, total), 1)} for r in rows],
        "total_sgd": round(total / 100, 2),
        "note": "Simulated payout report — the shape a shelter treasurer would actually receive.",
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(SITE / "index.html")


app.mount("/", StaticFiles(directory=SITE, html=True), name="site")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")
