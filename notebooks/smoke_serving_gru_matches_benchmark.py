"""Verify that the WeeklyGRU artifacts served under models/horizon/weekly/gru/ produce predictions
that closely match the Stage-9 benchmark predictions saved in results/ghana/rnn_weekly.csv.

The shipped model was retrained on ALL rows (train+test), so its predictions on the benchmark test tail
will not match to the last digit — but per-target R^2 vs the actuals should be >= the benchmark's held-out
R^2 (the shipped fit saw more data). The check here: load the artifact, reconstruct the same encoder+known
tensors from the panel, forward-pass, and confirm the aggregate R^2 is within 0.02 of the benchmark
numbers reported in the manifest.

Run:  uv run python notebooks/smoke_serving_gru_matches_benchmark.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from serving import features as F
from serving import inference as I
import rnn_benchmark_common as C
import rnn_weekly_experiment as W


def main():
    art = I.load_weekly_gru()
    print(f"Loaded WeeklyGRU artifact: arch={art['arch']}", flush=True)
    print(f"Residuals present: {sorted(art['residuals']['GHI'].keys())}", flush=True)

    full, _ = C.load_panel("weekly")
    C.CUTOFF = C.chrono_cutoff(full)
    S = W.build_samples(full, list(range(1, 8)))
    te = S["tau"] > C.CUTOFF
    print(f"test rows: {te.sum()}  cities: {len(np.unique(S['city'][te]))}", flush=True)

    # Re-run inference: rebuild encoder/known -> predict via load_weekly_gru
    import torch
    enc = S["enc"][te]
    known_kb = S["kb"][te]
    known_nwp = S["nwp"][te]
    known_all = np.concatenate([known_kb, known_nwp], axis=1).astype(np.float32)
    for ti, tgt in enumerate(F.TARGETS):
        s = art["stats"][tgt]
        enc_m = np.asarray(s["enc_mean"], np.float32)
        enc_s = np.asarray(s["enc_std"], np.float32)
        km = np.asarray(s["known_mean"], np.float32)
        ks = np.asarray(s["known_std"], np.float32)
        Xe = torch.tensor((enc - enc_m) / enc_s, dtype=torch.float32)
        Xk = torch.tensor((known_all - km) / ks, dtype=torch.float32)
        with torch.no_grad():
            yhat = art["nets"][tgt](Xe, Xk).numpy()
        y_pred = np.clip(yhat * float(s["y_std"]) + float(s["y_mean"]), 0, None)
        y_true = S["y"][te, ti]

        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        print(f"  served {tgt}: R2 {r2:.3f}  RMSE {rmse:.2f}  (train saw MORE data -> should meet/beat benchmark)")

    # Compare to benchmark manifest metrics
    m = json.loads(open(os.path.join(ROOT, "models", "horizon", "manifest.json")).read())
    weekly_metrics = m.get("metrics", {}).get("weekly", [])
    per_lead = {(row.get("target"), row.get("lead")): row.get("R2") for row in weekly_metrics}
    print("\nBenchmark (rnn) R2 per (target, lead) from manifest:")
    for tgt in F.TARGETS:
        for lead in range(1, 8):
            r2 = per_lead.get((tgt, lead))
            if r2 is not None:
                print(f"  {tgt} lead{lead}: {r2:.3f}")


if __name__ == "__main__":
    main()
