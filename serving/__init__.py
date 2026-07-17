"""Inference service for the Ghana solar forecasting horizon models (day-ahead / weekly / monthly).

See docs/2026-07-16-inference-api-design.md for the full API design. The package is split so training and
serving share one feature builder (`features.py`) and can never drift.
"""
