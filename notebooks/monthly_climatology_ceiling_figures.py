"""
Figures for the monthly climatology / predictability-ceiling study
(docs/2026-07-16-ghana-monthly-forecast.md).

Reads the raw hourly Ghana NSRDB (datasets/ghana_pooled/merged_data.csv) for the seasonal-cycle picture
and results/ghana/monthly_climatology.csv for the leave-one-year-out scores. No retraining.

Self-contained by design (per the one-script-per-assessment preference): carries its own save/palette
rather than importing ghana_figures.py, so this experiment's plotting stands alone.

  monthly_seasonal_cycle.png  -- what climatology forecasts: monthly-mean daytime GHI/DNI/DHI vs month,
                                 one line per city coloured by latitude. The large, predictable seasonal
                                 signal: a strong wet/dry cycle -- DNI peaks in the dry season (Nov-Feb)
                                 and bottoms in the Jun-Aug wet season (cloud, not dust, sets the mean).
  monthly_forecast_skill.png  -- the ceiling: (left) monthly nRMSE per benchmark per component -- the
                                 climatology forecaster is lowest, clear-sky towers (atmosphere matters);
                                 (right) skill vs climatology of the cheap alternatives -- all ~0 or below,
                                 i.e. nothing cheap beats the seasonal normal at monthly range.

Run:  python notebooks/monthly_climatology_ceiling_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
RES = os.path.join(ROOT, "results", "ghana", "monthly_climatology.csv")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

TARGETS = ["GHI", "DNI", "DHI"]
CS = {"GHI": "Clearsky GHI", "DNI": "Clearsky DNI", "DHI": "Clearsky DHI"}
CSK = 10.0
MODELS = ["climatology", "year_persistence", "prevmonth_persistence", "clearsky"]
MLAB = {"climatology": "Climatology (deployable)", "year_persistence": "Year persistence",
        "prevmonth_persistence": "Prev-month persistence", "clearsky": "Clear-sky (astronomy)"}
# Okabe-Ito, consistent with the day-ahead/weekly figures
MCOL = {"climatology": "#009E73", "year_persistence": "#0072B2",
        "prevmonth_persistence": "#E69F00", "clearsky": "#999999"}
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


# ================================================================= Figure 1: seasonal cycle
def fig_seasonal_cycle():
    df = pd.read_csv(SRC)
    day = df[df[CS["GHI"]] > CSK]
    # per-(city, month) climatology = mean over years; keep latitude for colouring
    clim = day.groupby(["City", "Month"])[TARGETS].mean().reset_index()
    lat = day.groupby("City")["Latitude"].first()
    lo, hi = lat.min(), lat.max()
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    x = np.arange(1, 13)
    for ax, t in zip(axes, TARGETS):
        for city, g in clim.groupby("City"):
            g = g.sort_values("Month")
            col = cmap((lat[city] - lo) / (hi - lo))
            ax.plot(g["Month"], g[t], color=col, lw=1.3, alpha=0.8)
        nat = clim.groupby("Month")[t].mean()
        ax.plot(nat.index, nat.values, color="#D55E00", lw=3, zorder=5, label="national mean")
        ax.set_title(t, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_xticks(x); ax.set_xticklabels(MONTHS)
        ax.set_ylabel("Monthly-mean daytime irradiance (W/m²)")
    dni_nat = clim.groupby("Month")["DNI"].mean()
    axes[1].axvspan(6, 8, color="#0072B2", alpha=0.07, zorder=0)        # Jun-Aug wet-season minimum
    axes[1].annotate("wet-season\nminimum", xy=(7, dni_nat.loc[7]), xytext=(4.2, 250),
                     fontsize=9, color="#124a63",
                     arrowprops=dict(arrowstyle="->", color="#124a63", lw=1.2))
    axes[1].annotate("dry-season\npeak", xy=(12, dni_nat.loc[12]), xytext=(9.0, 470),
                     fontsize=9, color="#7a3d0a",
                     arrowprops=dict(arrowstyle="->", color="#7a3d0a", lw=1.2))
    axes[0].legend(loc="lower center", fontsize=9, framealpha=0.9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("Latitude °N  (south → north)")
    fig.suptitle("What a monthly forecast actually predicts: the solar seasonal cycle across Ghana\n"
                 "each line = one city's 2017–2019 climatology · a strong wet/dry cycle — DNI peaks in the "
                 "dry season, bottoms in the Jun–Aug wet season", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.96, 0.90])
    save(fig, "monthly_seasonal_cycle.png")


# ================================================================= Figure 2: the ceiling
def fig_forecast_skill():
    res = pd.read_csv(RES)
    a = res[res.scope == "ALL"]

    def get(metric, model, t):
        r = a[(a.model == model) & (a.target == t)]
        return float(r.iloc[0][metric]) if len(r) else np.nan

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(TARGETS)); w = 0.2

    # LEFT: monthly nRMSE per model per component
    for i, model in enumerate(MODELS):
        vals = [get("nRMSE", model, t) for t in TARGETS]
        bars = axL.bar(x + (i - 1.5) * w, vals, w, color=MCOL[model], label=MLAB[model])
        for b, v in zip(bars, vals):
            axL.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                     va="bottom", fontsize=7.5)
    axL.set_xticks(x); axL.set_xticklabels(TARGETS, fontweight="bold")
    axL.set_ylabel("Monthly nRMSE  (lower = better)")
    axL.set_title("Monthly-mean forecast error by benchmark", fontweight="bold")
    axL.legend(fontsize=8.5, loc="upper left")

    # RIGHT: skill vs climatology of the cheap alternatives (climatology itself = 0 baseline)
    alts = ["year_persistence", "prevmonth_persistence"]
    axR.axhline(0, color="#009E73", lw=2)
    axR.text(len(TARGETS) - 0.5, 0.008, "climatology floor", ha="right", va="bottom",
             fontsize=8.5, color="#009E73")
    for i, model in enumerate(alts):
        vals = [get("skill_vs_clim", model, t) for t in TARGETS]
        off = (i - 0.5) * 0.32
        bars = axR.bar(x + off, vals, 0.32, color=MCOL[model], label=MLAB[model])
        for b, v in zip(bars, vals):
            axR.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.008),
                     f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    axR.set_xticks(x); axR.set_xticklabels(TARGETS, fontweight="bold")
    axR.set_ylabel("Skill vs climatology  (1 − RMSE / RMSE$_{clim}$)")
    axR.set_title("Does anything cheap beat climatology? No.", fontweight="bold")
    axR.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("The monthly predictability ceiling — climatology is near-optimal at monthly range\n"
                 "pooled leave-one-year-out over Ghana cities with ≥2 years (NSRDB 2017–2019)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save(fig, "monthly_forecast_skill.png")


if __name__ == "__main__":
    fig_seasonal_cycle()
    fig_forecast_skill()
    print("done -> docs/figures/")
