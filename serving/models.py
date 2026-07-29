"""
Torch model definitions shared by training (notebooks/rnn_weekly_experiment.py) and serving
(serving/inference.py). Keeping the `nn.Module` class in one place is what lets `torch.load` on the
serving side reconstruct exactly the graph the training script fit.

WeeklyGRU is the Stage-9 "gapped GRU": one pooled model per target across all cities and all 7 leads,
reading a K-day same-hour history window into a single GRU cell and fusing it with a known-block MLP.
See docs/2026-07-28-stage-9-rnn-benchmark.md for the benchmark result.
"""
from __future__ import annotations
import torch
import torch.nn as nn

# Kept in sync with notebooks/rnn_weekly_experiment.py:HID; changing here needs a retrain.
WEEKLY_HID = 40
WEEKLY_K_DAYS = 7


class WeeklyGRU(nn.Module):
    """3-channel (GHI/DNI/DHI) same-hour daily history -> single point forecast for one target.

    Inputs
      enc:   (batch, K_DAYS, 3)  standardised same-hour history ending at issue time tau - 24*lead
      known: (batch, known_dim)  standardised [zenith, cs_ghi, cs_dni, cs_dhi, lat,
                                              sin(2pi H/24), cos(2pi H/24),
                                              sin(2pi DOY/365), cos(2pi DOY/365),
                                              lead/7]

    Output
      (batch,) standardised prediction; caller de-standardises with y_std/y_mean and clips >= 0.
    """
    def __init__(self, known_dim: int, hid: int = WEEKLY_HID):
        super().__init__()
        self.gru = nn.GRU(3, hid, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hid + known_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, enc: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(enc)
        return self.head(torch.cat([h[-1], known], dim=1)).squeeze(-1)
