# Stage 2 — Three training strategies + day-ahead v1 (2026-07-12)

[← Back to roadmap](session.md) · Prev: [Stage 1 — Ghana replication](stage-1-ghana-replication.md) ·
Next: [Stage 3 — DNI ceiling & NWP →](stage-3-dni-ceiling-nwp.md)

**Date:** 2026-07-12 · **Author:** Prince Asiedu
**Commits:** `fcf0cd8` (3-training-strategy) · `f0c3c4f` (training/eval graphs) · `6279ee3` (day-ahead v1)
**Docs:** `docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md` ·
`docs/2026-07-12-ibadan-model-ghana-generalization.md` · `docs/2026-07-12-ghana-day-ahead-forecast.md`

---

## Context

With one city working (Stage 1), the question became **how to train and evaluate across all 16 Ghana
cities** in a way that's honest about generalisation — and to produce a first real **day-ahead** forecast.

## What was tried — three training strategies

1. **Reuse the Ibadan model** directly on Ghana — does a Nigeria-trained model generalise across the border?
   (documented in `…-ibadan-model-ghana-generalization.md`).
2. **Pooled national model** — train on all cities together, holding out a fraction of each city's data
   (per-city hold-out).
3. **Hold out an entire city** — train on 15, test on the 16th (spatial generalisation, the hardest test).

Plus a first **day-ahead forecast** (`…-ghana-day-ahead-forecast.md`, commit `6279ee3`) and evaluation
graphs (`f0c3c4f`).

## Results / what was learned

- The **pooled national** model is the practical base — it uses all cities' data while still being testable
  per city.
- Established the **16-city evaluation harness**, the coordinate/elevation source
  (`datasets/ghana_pooled/merged_data.csv`), and a chronological hold-out convention reused by every later
  stage.
- The day-ahead cut exposed the problem that dominates Stage 3: **DNI (the direct beam) would not improve**
  no matter the learner or target — a plateau around nRMSE ≈ 0.40, R² ≈ 0.45.

## The pivot it set up

The DNI plateau looked like a *model* problem but turned out to be an *information* problem — which is the
whole story of Stage 3.

## Key artifacts

- `notebooks/ghana_pooled_pipeline.py`, `notebooks/ghana_dayahead_pipeline.py`,
  `notebooks/ghana_dni_experiment.py`
- The three Stage-2 docs listed above.
