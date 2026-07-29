# Stage 8 — Full uv project management (2026-07-17)

[← Back to roadmap](session.md) · Prev: [Stage 7 — Building the inference layer](stage-7-building-inference-layer.md) ·
Next: [Stage 9 — RNN benchmark →](stage-9-rnn-benchmark.md)

**Date:** 2026-07-17 · **Author:** Prince Asiedu
**Commit:** `e4c2afa` (same commit as Stage 7)
**Files:** `pyproject.toml` · `uv.lock` · `.python-version` · `.gitignore`

---

## Context

Standardise the project's tooling on **uv**. Started as a simple `pip → uv pip install` doc swap, then
converted to **full uv project management** with `pyproject.toml` as the single source of truth.

> **In plain terms**
> *What:* Standardise how the project's Python environment is managed — moving from scattered `pip`/`requirements.txt` to `uv`, with `pyproject.toml` as the one place that defines every dependency.
> *Why:* A single source of truth for dependencies is what makes the "clone it and run it" path actually reproducible instead of "works on my machine."
> *How it shaped the project:* Every run command in the project (train, export, serve) is now a `uv run …`, which is the workflow the whole roadmap points to.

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

> **In plain terms**
> *What:* Core dependencies (so plain `uv sync` runs both models and API) plus optional extras (`viz`, `notebooks`, `deep-learning`) went into `pyproject.toml`; a `uv.lock` pins all 158 packages; the Python pin moved 3.9 → 3.13 (numpy 2 needs ≥3.11); and both `requirements.txt` files were deleted.
> *Why:* Splitting core from optional extras keeps a basic install lightweight while still allowing heavier tools on demand, and the lockfile freezes exact versions for anyone reproducing.
> *How it shaped the project:* The same "optional extra" pattern is exactly how Stage 9 later adds its `deep-forecasting` dependencies without burdening the core install.

## The version-mismatch it surfaced (and how it was resolved)

- A fresh lock resolved **sklearn 1.9.0 / numpy 2.5.1** — newer than the **1.7.1** the pickled models were
  built with — triggering `InconsistentVersionWarning`.
- Rather than pin backwards, the artifacts were **rebuilt inside the uv env** (`uv run python
  notebooks/export_inference_artifacts.py`) so the toolchain and the models agree.
- Re-verified the full pipeline live: `uv sync → uv run export → uv run uvicorn` — `/health` reports the
  locked versions (sklearn 1.9.0 / numpy 2.5.1 / pandas 3.0.3), all endpoints 200, no version warnings.

> **In plain terms**
> *What:* The fresh lock pulled newer scikit-learn/numpy than the saved model files were built with, which triggered version warnings. Rather than pin backwards, the models were simply rebuilt inside the new environment so the tools and the models agree — then the full pipeline was re-verified live.
> *Why:* Rebuilding the artifacts (instead of freezing old library versions) keeps the project on current, supported tooling without a warning cloud over every prediction.
> *How it shaped the project:* It cements the rule that models are cheap to regenerate from the export script, so the environment can always move forward.

## The workflow now

```bash
uv sync                                                   # env from pyproject.toml + uv.lock
uv run python notebooks/export_inference_artifacts.py     # build artifacts -> models/horizon/
uv run uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

No `pip`, no `requirements.txt`. `models/` and `datasets` are git-ignored, so the reproducible path is
`uv sync` + re-running the export.

> **In plain terms**
> *What:* The everyday routine is now three commands: `uv sync` to build the environment, `uv run … export` to build the model artifacts, and `uv run uvicorn …` to serve — no `pip`, no `requirements.txt`.
> *Why:* Because `models/` and `datasets` are git-ignored, "sync then re-run the export" is the whole reproducible path, which is far simpler than shipping large binaries.
> *How it shaped the project:* This is the canonical run recipe quoted at the bottom of the roadmap and every stage that follows.

## Left deliberately

The many `python notebooks/…` reproduce snippets in historical analysis docs were left as-is (they run in an
activated venv); the legacy Ibadan `README_TECHNICAL.md` §10 blueprint keeps its own illustrative commands.

> **In plain terms**
> *What:* The old `python notebooks/…` snippets scattered through historical analysis docs were left untouched on purpose, as was the legacy Ibadan technical blueprint.
> *Why:* Those still run fine inside an activated venv, and rewriting every historical snippet would be churn for little gain.
> *How it shaped the project:* Sweeping those remaining snippets to `uv run` is logged as an ops-hardening item on the road ahead, not a blocker.
