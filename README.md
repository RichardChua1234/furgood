# Fur Good — AI-powered fundraising for PetFinder.my, shelters and rescuers

Submission for **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)**
(Kaggle Research Hackathon, 15 Dec 2026 → 28 Feb 2027, US$50,000 prize pool).

> A lonely "Donate Now" button rarely sparks the impulse. **Fur Good** turns everyday pet-lover
> moments — looking at a photo, sharing a profile, answering a quiz — into sponsor-funded micro-donations,
> with machine learning doing real work at every step, at a running cost a shelter can actually afford.

**Live demo: <https://richardchua1234.github.io/furgood/>** — open it and click; every verdict is computed
in your browser from the exported models. No sign-in, no card, nothing to install.

**Demo video (2:52): <https://youtu.be/Yvij03fa4Qk>** — the shortlist is decided on this alone, so it is
built to be checkable: every frame is a screenshot of the running service, and the narration says exactly
what the screen shows.

## Two interchangeable backends, one set of models

The reference implementation is one FastAPI service (`app/server.py`) with a SQLite ledger. A submission
that has to stay online through a two-month judging window should not depend on one container staying up,
so the same UI also runs **fully static** (GitHub Pages, `docs/`):

| | server build | static build |
|---|---|---|
| scoring | `app/server.py` dot product over `site/models/*.json` | `site/api.js`, same JSON, same arithmetic |
| ledger | SQLite file, shared | `localStorage`, per visitor |
| needs | one small VPS | nothing — a CDN |

The site detects which one is present and uses it. That equivalence is **tested, not asserted**:
`python tools/compare_backends.py` serves both, sends identical inputs down each, and diffs the verdicts
field by field. It currently reports `ALL BACKEND COMPARISONS MATCH` across 21 fields. And
`python tools/verify_live.py` opens the deployed URL in a real browser and checks it scores, decides and
renders.

Everything below is reproducible from this repo, and every number comes from a script in it.

## The honest part (read this first)

This project trained **three** models. **One of them failed, and it was deleted rather than shipped.**

| Model | Job in the product | Status | Measured |
|---|---|---|---|
| `propensity` | decide *who* sees the ask, so asks are not wasted | **shipped** | ROC-AUC **0.934** (vs 0.500 ask-everyone); top decile captures **38.7%** of donation money; **3.9×** more raised per ask |
| `credibility` | verify a community action is a real human before a sponsor pays | **shipped** | PR-AUC **0.887** logistic / 0.881 HGB (vs 0.571 rule baseline, **+55%**) |
| `appeal` | guess which pet photo visitors will click | **DELETED** | R² **≤ 0** — worse than predicting the average |

The appeal model was the obvious crowd-pleaser, and it is the one that does not work. Trained on
9,912 real Pawpularity photos, five-fold cross-validated:

| Predictor | R² | Spearman | Top-decile uplift |
|---|---|---|---|
| predict the mean | 0.00 | 0.00 | — |
| the 12 published composition flags | −0.0004 | 0.020 | +3.1% |
| 29 cheap pixel features (brightness, contrast, edge energy, subject fill, …) | −0.0026 | 0.016 | +2.0% |
| gradient boosting on the same pixel features | −0.0668 | −0.003 | −1.4% |

**Appeal is not predictable from cheap photo measurements.** Rather than ship a number that looks
impressive and means nothing, the component was replaced with something that *can* be defended:

**Photo Coach** measures the photograph and returns an actionable fix list. It claims nothing about how
the photo will be received. Its measurements are validated before use — not against the shipped flags
(noisy, and they agree with almost nothing: max |ρ| = 0.11), but against **controlled ground truth**:
real photos degraded by a known amount, one driver at a time, with the measurement required to recover
the known ordering. Per-photo Spearman, averaged over 200 real photos:

| measurement | driven by | ρ | % change at strongest level | verdict |
|---|---|---|---|---|
| edge energy (sharpness) | blur σ | **−1.000** | large | ✅ shipped |
| contrast | blur σ | **−1.000** | large | ✅ shipped |
| brightness | exposure | **+1.000** | large | ✅ shipped |
| dark_frac | exposure | **−1.000** | large | ✅ shipped |
| subject_fill | subject size | **+0.805** | — | ✅ shipped |
| centre_brightness | subject position | 0.000 | none | ❌ **dropped** |

**v1 of this failed 4 of 6, and the post-mortem is the substance:** sharpness is unmeasurable at 64×64
(downscaling removes the frequencies blur destroys — ρ ≈ 0.0); the driver for "animal is small in frame"
re-normalised the frame instead of shrinking the subject; and correlating all variants *pooled* mixes
*which photo* with *how degraded*, which dragged every ρ toward zero. Fixes: measure at 192×192, vary one
driver at a time, hold the photo fixed per correlation. Advice is emitted **only** for validated
measurements, enforced in code — the browser builds its fix list from the validated list at runtime.

Removing the false model made the product better, not worse: the featured gallery now ranks by how long
a pet has waited — a number we actually know, and the fairer queue anyway.

## Why this should win (mapped to the published rubric)

- **Data Science & Modeling (30%)** — two shipped models doing real jobs with deliberate baselines,
  stratified 5-fold CV, calibration (Brier 0.087) and reliability tables, cost-aware thresholds, plus a
  documented *negative* result and a validation harness for the component that replaced it
  (`artifacts/metrics.json`, `artifacts/photo_coach.json`).
- **Impact & Viability (30%)** — an explicit money path (visitor action → sponsor or paid tool →
  simulated payment → ledger → shelter payout), the abuse safeguards the brief asks for, and a fairness
  queue instead of an engagement-maximising one.
- **Functionality & UX (20%)** — a working system judges can drive on fresh inputs. Photo scoring and
  the coach run in the visitor's browser; the demo video's frames are screenshots of this service
  answering real requests, not mock-ups.
- **Operating Cost & Margin (10%)** — classical models exported as JSON, client-side inference, one
  small server and one SQLite file. No GPU, no per-request inference bill. Cost per 1,000 users vs
  funds raised is in the writeup.
- **Writeup & Demo (10%)** — plain language, a ≤3-minute walkthrough (154 s, verified), and limitations
  stated rather than hidden.

Entered for the **Budget Deployment**, **Community Engagement** and **Premium Feature** category awards.

## Repository layout

```
src/furgood/
  synth.py             documented synthetic data generator (no PetFinder.my data is scraped, ever)
  train.py             training + honest evaluation for the tabular models (propensity, credibility)
  train_appeal.py      the flags-only appeal model — kept in the record as a failed experiment
  train_appeal_v2.py   the pixel-feature appeal model — also failed, also documented
  photo_coach.py       measurement validation (controlled degradation) + fix list
  features.py          shared feature contracts
app/server.py          FastAPI service: /api/claim /api/ask /api/checkout /api/ledger /api/health
site/                  the browser app (client-side scoring, canvas-based photo coach)
site/api.js            server-first API layer with a browser-side evaluator for the same endpoints
docs/                  the static build published to GitHub Pages (generated from site/)
tools/capture_frames.py   drives the live app over CDP to produce the demo frames
tools/rebuild_demo.sh     one command: narrate → serve → capture → compose → verify the video
tools/export_coach.py     exports coach thresholds + a real sample photo to the browser
tools/compare_backends.py proves the server and browser paths return identical verdicts
tools/verify_live.py      opens the deployed URL in a real browser and asserts it works
tools/publish_pages.sh    syncs site/ to docs/ and publishes GitHub Pages
artifacts/             metrics.json, photo_coach.json, narration.json, frames/, voice/
```

## Reproduce

```bash
python -m furgood.synth            # regenerates the synthetic datasets
python -m furgood.train            # trains + evaluates the shipped models -> artifacts/metrics.json
python -m furgood.photo_coach      # validates the coach measurements -> artifacts/photo_coach.json
python -m uvicorn app.server:app   # serves the working system on 127.0.0.1:8080
bash tools/rebuild_demo.sh         # rebuilds and re-verifies the demo video
```

Data: the two permitted starter datasets (`petfinder-adoption-prediction`,
`petfinder-pawpularity-score`) downloaded through the Kaggle API. Real photos are used only to train and
validate the models; **no requests are ever made to the live PetFinder.my site or app.**

## Rules we comply with

- No scraping, crawling or automated requests to the live PetFinder.my site/app — synthetic data plus the
  two permitted starter datasets only
- No live payment processing: checkout is sandbox/simulated, and no card details are ever collected
- Purely digital fundraising, no physical merchandise or logistics
- Code released under MIT (OSI-approved); documentation under CC BY 4.0
- No credentials or API keys committed or placed in the submitted notebook

## Licence

MIT — see `LICENSE`. Documentation and writeup text: CC BY 4.0.
