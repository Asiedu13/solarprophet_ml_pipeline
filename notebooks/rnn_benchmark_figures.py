"""
Figures for the RNN benchmark results (docs/2026-07-18-rnn-dayahead-benchmark-results.md).

Reads results/ghana/rnn_dayahead.csv + rnn_weekly.csv and writes PNGs to docs/figures/:
  rnn_dayahead_r2.png          grouped bars: pooled R2 by model x target (the headline)
  rnn_dayahead_dni_latitude.png DNI R2 vs latitude, RF+NWP vs best deep model (the north-south signature)
  rnn_dayahead_calibration.png  PICP of the 80% interval by target (TFT / N-HiTS) vs the 0.80 nominal
  rnn_weekly_r2_decay.png       R2 vs lead, 3 panels, RF floor / RF+NWP / GRU (the weekly flip)
  rnn_weekly_margin.png         GRU advantage over RF+NWP (dR2) vs lead, per target (the widening gap)

Palette: Okabe-Ito (colourblind-safe by construction); colour is bound to the entity (RF+NWP is always the
same blue, the NWP-free floor is always neutral grey), never to rank. Run:
  uv run --extra viz python notebooks/rnn_benchmark_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "ghana")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito, assigned by entity (fixed order, never cycled). Floor = neutral grey.
C = {"rf_lag_only": "#9AA0A6", "rf_lag_nwp": "#0072B2", "gru": "#E69F00",
     "tft": "#009E73", "nhits": "#D55E00", "rnn": "#E69F00"}
LAB = {"rf_lag_only": "RF lag-only (floor)", "rf_lag_nwp": "RF+NWP (deployed)", "gru": "GRU",
       "tft": "TFT", "nhits": "N-HiTS", "rnn": "GRU (weekly)"}
TGT_C = {"GHI": "#56B4E9", "DNI": "#E69F00", "DHI": "#009E73"}   # target as the category (different charts)
TARGETS = ["GHI", "DNI", "DHI"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10.5, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.edgecolor": "#666666", "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT), flush=True)


def dayahead_r2(da):
    a = da[da.city == "ALL"].set_index(["model", "target"])
    models = ["rf_lag_only", "rf_lag_nwp", "gru", "tft", "nhits"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    w = 0.15
    x = np.arange(len(TARGETS))
    for i, m in enumerate(models):
        vals = [a.loc[(m, t), "R2"] for t in TARGETS]
        bars = ax.bar(x + (i - 2) * w, vals, w, color=C[m], label=LAB[m],
                      edgecolor="white", linewidth=0.6, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(TARGETS)
    ax.set_ylabel("R²  (pooled, 16 cities)"); ax.set_ylim(0, 1.02)
    ax.set_title("Day-ahead accuracy — deep models beat the NWP-free floor, not RF+NWP")
    ax.legend(ncol=5, fontsize=8.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="x", visible=False)
    save(fig, "rnn_dayahead_r2.png")


def dayahead_latitude(da):
    d = da[(da.target == "DNI") & (da.city != "ALL")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m in ["rf_lag_nwp", "nhits"]:
        s = d[d.model == m].sort_values("lat")
        ax.scatter(s.lat, s.R2, color=C[m], s=42, zorder=3, edgecolor="white", linewidth=0.6, label=LAB[m])
        z = np.polyfit(s.lat, s.R2, 1)
        xs = np.array([s.lat.min(), s.lat.max()])
        ax.plot(xs, np.polyval(z, xs), color=C[m], lw=2, alpha=0.55, zorder=2)
    ax.set_xlabel("Latitude (°N)  — coast → dusty north")
    ax.set_ylabel("DNI R²  (per city)")
    ax.set_title("The latitude signature holds — northern DNI is far more forecastable")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "rnn_dayahead_dni_latitude.png")


def dayahead_calibration(da):
    a = da[da.city == "ALL"].set_index(["model", "target"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    w = 0.3
    x = np.arange(len(TARGETS))
    for i, m in enumerate(["tft", "nhits"]):
        vals = [a.loc[(m, t), "PICP80"] for t in TARGETS]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, color=C[m], label=LAB[m],
                      edgecolor="white", linewidth=0.6, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8, color="#333333")
    ax.axhline(0.80, color="#333333", lw=1.4, ls="--", zorder=4)
    ax.text(len(TARGETS) - 0.5, 0.815, "nominal 0.80", ha="right", va="bottom", fontsize=8.5, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(TARGETS)
    ax.set_ylabel("PICP of the 80% interval"); ax.set_ylim(0, 1.05)
    ax.set_title("The deep models' dividend — calibrated uncertainty the point RF can't give")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(axis="x", visible=False)
    save(fig, "rnn_dayahead_calibration.png")


def weekly_decay(wk):
    a = wk[wk.city == "ALL"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), sharex=True)
    for ax, tgt in zip(axes, TARGETS):
        for m in ["rf_lag_only", "rf_lag_nwp", "rnn"]:
            s = a[(a.target == tgt) & (a.model == m)].sort_values("lead")
            ax.plot(s.lead, s.R2, marker="o", ms=5, lw=2, color=C[m], label=LAB[m] if tgt == "GHI" else None,
                    zorder=3)
        ax.set_title(tgt); ax.set_xlabel("Lead (days)"); ax.set_xticks(range(1, 8))
        ax.set_ylim(0.2, 1.0)
    axes[0].set_ylabel("R²  (pooled, 16 cities)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Weekly — the GRU beats RF+NWP at every lead, and the gap widens as RF+NWP decays",
                 fontsize=12, y=1.02)
    save(fig, "rnn_weekly_r2_decay.png")


def weekly_margin(wk):
    a = wk[wk.city == "ALL"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for tgt in TARGETS:
        rn = a[(a.target == tgt) & (a.model == "rnn")].set_index("lead")["R2"]
        rf = a[(a.target == tgt) & (a.model == "rf_lag_nwp")].set_index("lead")["R2"]
        d = (rn - rf).sort_index()
        ax.plot(d.index, d.values, marker="o", ms=6, lw=2.2, color=TGT_C[tgt], label=tgt, zorder=3)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xlabel("Lead (days)"); ax.set_ylabel("GRU R² − RF+NWP R²")
    ax.set_xticks(range(1, 8))
    ax.set_title("The GRU's edge over RF+NWP grows with lead (a stale single lag hurts the RF)")
    ax.legend(frameon=False, fontsize=9.5, title="target", loc="upper left")
    save(fig, "rnn_weekly_margin.png")


def main():
    da = pd.read_csv(os.path.join(RES, "rnn_dayahead.csv"))
    wk = pd.read_csv(os.path.join(RES, "rnn_weekly.csv"))
    dayahead_r2(da)
    dayahead_latitude(da)
    dayahead_calibration(da)
    weekly_decay(wk)
    weekly_margin(wk)
    print("done")


if __name__ == "__main__":
    main()
