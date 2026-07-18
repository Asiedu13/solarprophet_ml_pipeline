# Stage 8 — Full uv project management (2026-07-17)

[← Back to roadmap](session.md) · Prev: [Stage 7 — Building the inference layer](stage-7-building-inference-layer.md)

**Date:** 2026-07-17 · **Author:** Prince Asiedu
**Commit:** `e4c2afa` (same commit as Stage 7)
**Files:** `pyproject.toml` · `uv.lock` · `.python-version` · `.gitignore`

---

## Context

Standardise the project's tooling on **uv**. Started as a simple `pip → uv pip install` doc swap, then
converted to **full uv project management** with `pyproject.toml` as the single source of truth.

## What was done

- **`pyproject.toml` = single source of truth:**
  - **Core deps** (always): pandas, numpy, scikit-learn, joblib, pvlib, requests, fastapi,
    uvicorn[standard], pydantic — so plain `uv sync` runs both the models and the API.
  - **Optional extras:** `viz` (matplotlib/seaborn/plotly), `notebooks` (jupyter), `deep-learning`
    (tensorflow). Install with `uv sync --extra …` or `--all-extras`.
  - `[tool.uv] package = false` — it's an application/workspace, not a distributable wheel.
- **Lockfile & env:** generated **`uv.lock`** (158 packages); `uv sync` creates the managed `.venv`.
- **`.python-version` 3.9 → 3.13** (the old pin violated `requires-python >=3.11`; numpy 2 needs ≥3.11).
- **Deleted** both `requirements.txt` files; added `.venv/` + `*.egg-info/` to `.gitignore`.
- **Docs** switched to `uv sync` / `uv run` across `serving/README.md`, the design doc,
  `README_TECHNICAL.md` (version-pinning note now points to `uv.lock`), `ACCRA_RUNBOOK.md`, and two
  reproduce blocks.

## The version-mismatch it surfaced (and how it was resolved)

- A fresh lock resolved **sklearn 1.9.0 / numpy 2.5.1** — newer than the **1.7.1** the pickled models were
  built with — triggering `InconsistentVersionWarning`.
- Rather than pin backwards, the artifacts were **rebuilt inside the uv env** (`uv run python
  notebooks/export_inference_artifacts.py`) so the toolchain and the models agree.
- Re-verified the full pipeline live: `uv sync → uv run export → uv run uvicorn` — `/health` reports the
  locked versions (sklearn 1.9.0 / numpy 2.5.1 / pandas 3.0.3), all endpoints 200, no version warnings.

## The workflow now

```bash
uv sync                                                   # env from pyproject.toml + uv.lock
uv run python notebooks/export_inference_artifacts.py     # build artifacts -> models/horizon/
uv run uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

No `pip`, no `requirements.txt`. `models/` and `datasets` are git-ignored, so the reproducible path is
`uv sync` + re-running the export.

## Left deliberately

The many `python notebooks/…` reproduce snippets in historical analysis docs were left as-is (they run in an
activated venv); the legacy Ibadan `README_TECHNICAL.md` §10 blueprint keeps its own illustrative commands.
