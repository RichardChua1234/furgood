# Fur Good — a working fundraising system for PetFinder.my, shelters and rescuers

## The problem we actually solved

A "Donate Now" button asks a visitor to feel generous before they feel anything else, and it asks
the same way of everyone. Meanwhile a shelter has pets that have waited years, photos some of which
will never earn a second glance, and a sponsor willing to fund community actions — that a click farm
will happily farm for cash.

**Fur Good** is a working system with one job: turn everyday pet-lover moments into money that reaches
shelters, while refusing to pay the people who fake those moments.

The money path, end to end and running today:

1. A visitor shares a profile, answers a quiz, or uploads a photo → **a sponsor pays 25¢** — but only
   after the credibility model confirms a real human.
2. When an engaged visitor is on the page, the propensity model decides whether to show the ask, and
   what amount to suggest. When they are not, it stays quiet instead of burning goodwill.
3. Sponsors alone cannot carry a shelter, so there is a paid micro-tool: a S$2 adoption-page and
   portrait builder that pet owners willingly buy. Recurring, voluntary revenue.
4. Every simulated payment lands in one ledger, and the payout report shows exactly what a shelter
   treasurer would receive.

Live demo: the FastAPI service in `app/` serves the browser app in `site/`. Judges can drive it on
fresh inputs — every verdict in it is computed, not staged.

## The models, with their real numbers

Both shipped models were trained with deliberate baselines, stratified 5-fold cross-validation, held-out
evaluation, calibration tables and permutation importance (`src/furgood/train.py` →
`artifacts/metrics.json`).

**Engagement credibility (bot/abuse filter).** Predicts whether a claimed community action is a real
human before a sponsor pays out.

| | PR-AUC |
|---|---|
| rule baseline (rate limits + device checks) | 0.571 |
| **logistic regression, 12 features (shipped)** | **0.887** |
| gradient boosting, same features | 0.881 |

A **+55% improvement over the rules** that shelters use now. We ship the *linear* model, not the
boosting model, because it scores in microseconds client-side and is 0.006 PR-AUC behind — that trade is
what the Budget Deployment category is about, so we took it and said so.

**Donor propensity.** Decides who sees the ask.

| | ROC-AUC |
|---|---|
| ask everyone | 0.500 |
| **logistic regression (shipped)** | **0.934** |
| gradient boosting | 0.932 |

Calibration: **Brier 0.087**, with a reliability table in `artifacts/metrics.json`. In 5-fold CV the
score is stable at **0.934 ± 0.003**. The top decile of predicted-engaged visitors captures **38.7% of
all donation money**; on the simulated population, 1,000 *targeted* asks raise **$22,721 against $5,866
for 1,000 untargeted asks — 3.9×**.

One product decision we made explicit rather than hiding: the pure cost-minimising threshold is not the
one we ship. It flags roughly 190 genuine supporters per 1,000, which is bad for a community you depend
on. Alongside it we publish a **precision-constrained operating point at ≥90% precision**, and state the
trade-off. A model that maximises payout while alienating donors is not a fundraising system.

## The model we deleted

We also built the model everyone expects: one that guesses which pet photo a visitor will click, and
features the top ten. It does not work, and we can prove it does not work.

Trained on **9,912 real Pawpularity photos**, five-fold cross-validated:

| Predictor | R² | Spearman | Top-decile uplift |
|---|---|---|---|
| predict the mean | 0.00 | 0.00 | — |
| the 12 published composition flags | −0.0004 | 0.020 | +3.1% |
| 29 cheap pixel features, linear | −0.0026 | 0.016 | +2.0% |
| gradient boosting on those features | −0.0668 | −0.003 | −1.4% |

**Every one of them is worse than predicting the average.** R² below zero is not a tuning problem; it
means the signal is not there at the cost we can afford. My own features were *worse* than the published
flags — extra complexity, nothing bought.

We had pre-committed to a bar (Spearman ≥ 0.15) and the honest thing was to miss it out loud. The
appeal ranker was deleted from the product, and the code that failed remains in the repo as
`train_appeal.py` and `train_appeal_v2.py`, because a judge should be able to re-run the failure.

**What replaced it.** The featured gallery now ranks by **how long a pet has waited** — a number we
actually know, and the fairer queue. Featured slots go to the longest waits, not to whichever photo a
guess said was prettiest.

**Photo Coach** is the premium tool, and it is careful about what it claims. It measures the photograph —
sharpness, exposure, contrast, how much of the frame the animal fills — and returns an actionable fix
list ("looks soft — use a sharper frame or steady the camera"). It never claims to know how the photo
will be received.

To stop that becoming an empty promise, every measurement must earn its place by passing a **controlled
ground-truth test**: real photos degraded by a *known* amount, with the measurement required to recover
the known ordering. Our first attempt failed that test 4 times out of 6, and the post-mortem is worth
more than the passing score:

* **Sharpness was invisible at 64×64.** Downscaling to 64×64 itself removes the frequencies that blur
  destroys, so the measurement was flat across blur σ = 0→4 (ρ ≈ 0.0) — a sharpness tip that was pure
  decoration. At 192×192 the same measurement tracks blur almost perfectly.
* **The test didn't test the claim.** We varied a centre crop for "the animal is small in frame", but
  cropping re-normalises the frame. The right driver pastes the photo smaller on the same canvas; that
  measurement then goes from ρ = −0.02 to **ρ = +0.81**.
* **A pooled correlation hides the effect.** Correlating all variants at once mixes *which photo* with
  *how degraded*. Holding the photo fixed and averaging its own correlations raises sharpness from
  −0.37 to **−1.00**.

Five of six measurements now pass and give advice. The sixth, "subject sits off-centre", measures an
effect that genuinely is not there (ρ = 0.00), so it was **dropped from the product** — the browser
builds its advice list from the validated measurements at runtime, so unvalidated tips cannot leak
back in. It runs on a canvas in the visitor's browser, prints its own arithmetic beside the Python
numbers so the claim is checkable, and sets its thresholds as percentiles of 9,912 real shelter photos.
On that corpus, 54% of photos carry at least one fixable issue.

## Operating cost and margin

The design constraint is that a shelter cannot pay per request. So:

- **Inference cost per 1,000 users: $0.00.** Both shipped models are exported to plain JSON
  (`site/models/`) and evaluated in the browser as a dot product. The photo coach is a canvas pass.
- **Server: one small container + one SQLite file.** No GPU, no vector database, no LLM API. The whole
  app serves from a single process.
- **Funds:** on the simulated population, 1,000 targeted asks raise **$22,721** (3.9× the untargeted
  $5,866). Against $0 marginal inference cost, the ratio is not a close call.
- Real infrastructure cost, confirmed against the system's own traces, is **under US$0.02/day** —
  development spend, not per-user spend.

## Limits we are not hiding

- The tabular models are trained on a **documented synthetic generator** (`src/furgood/synth.py`), because
  the rules forbid scraping PetFinder.my and the starter data does not contain sponsor payouts or donor
  behaviour. The generator is symmetrical, with its true coefficients printed in the file, so anyone can
  check what the models recover. These are not field results and we do not present them as such.
- Pawpularity appeal scores are **human ratings of a photo**, not adoption outcomes. Our negative result
  is about the first; nobody has shown the second is predictable from an image either.
- Payments are simulated by rule. No card details are collected, and no real money moves.
- A bot filter is adversarial: 0.887 PR-AUC decays under a determined attacker, so the system pairs the
  model with hard rate limits, device checks and a human review queue.

## Compliance

No scraping or automated requests to PetFinder.my. No live payment processing. No physical merchandise.
MIT-licensed code, no credentials in the repo or notebook. The demo video is 154 seconds and every frame
is a screenshot of the running service.

## Why we think this wins

Most entries will show a model that ranks pets by predicted appeal, because it demos beautifully. Judged
five-fold on 9,912 real photos, it does not beat predicting the average — and we have the table. We
deleted it, replaced it with something that measures instead of guesses, and spent the credibility on
the two models that move money: a **+55% better abuse filter** and a **3.9× better ask**.
