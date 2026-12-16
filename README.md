# Fur Good — AI-powered fundraising for PetFinder.my, shelters and rescuers

Submission for **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)**
(Kaggle Research Hackathon, 15 Dec 2026 → 28 Feb 2027, US$50,000 prize pool).

> A lonely "Donate Now" button rarely sparks the impulse. **Fur Good** turns everyday pet-lover
> moments — looking at a photo, sharing a profile, answering a quiz — into sponsor-funded micro-donations,
> with machine learning doing real work at every step, at a running cost a shelter can actually afford.

## Why this should win (mapped to the published rubric)

| Rubric | Weight | How this repo answers it |
|---|---|---|
| Data Science & Modeling | **30%** | three trained models doing real jobs — photo-appeal scoring, donor propensity, engagement credibility (bot/abuse filter). Each has a deliberately simple baseline, stratified cross-validation, calibration checks and error analysis (`artifacts/metrics.json`) |
| Impact & Viability | **30%** | an explicit money path (visitor action → sponsor or paid tool → simulated payment hook → ledger → shelter payout), plus the abuse safeguards the brief asks for |
| Functionality & UX | **20%** | a working system judges can drive on *fresh* inputs, not a slide deck |
| Operating Cost & Margin | **10%** | classical models and client-side inference; cost model per 1,000 active users vs expected funds raised |
| Writeup & Demo | **10%** | plain-language writeup, ≤3 minute walkthrough, costs and limitations stated honestly |

Also entered for the **Budget Deployment**, **Community Engagement** and **Premium Feature** category awards.

## Models

| Model | Job in the product | Type |
|---|---|---|
| `appeal` | grade a shelter photo, pick the 10 pets to feature today | computer vision (Pawpularity composition signals) |
| `propensity` | decide *who* sees the ask, so asks are not wasted | gradient boosting, tabular |
| `credibility` | verify a community action is a real human before a sponsor pays out | gradient boosting + rules |

## Repository layout

```
src/furgood/
  synth.py       documented synthetic data generator (no PetFinder.my data is scraped, ever)
  train.py       training + honest evaluation for the tabular models
  features.py    shared feature contracts
artifacts/       metrics.json and trained model artefacts
data/synthetic/  generated CSVs (regenerate any time: python -m furgood.synth)
notebook/        the reproducible Kaggle notebook (submitted as Project Files)
```

## Rules we comply with

- No scraping, crawling or automated requests to the live PetFinder.my site/app — synthetic data plus the
  two permitted starter datasets only
- No live payment processing: checkout is sandbox/simulated
- Purely digital fundraising, no physical merchandise or logistics
- Code released under MIT (OSI-approved); documentation under CC BY 4.0
- No credentials or API keys committed or placed in the submitted notebook

## Reproduce

```bash
python -m furgood.synth     # regenerates the synthetic datasets
python -m furgood.train     # trains + evaluates, writes artifacts/metrics.json
```

## Licence

MIT — see `LICENSE`. Documentation and writeup text: CC BY 4.0.
