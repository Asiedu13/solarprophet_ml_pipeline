"""
Figures for the weekly (168 h) NWP skill-vs-horizon DECAY study
(docs/2026-07-15-ghana-weekly-forecast.md).

Reads results/ghana/nwp_weekly.csv (7 direct per-lead models x 16 Ghana cities, 2025, interleaved
every-5th-day hold-out) and writes two PNGs to docs/figures/. No retraining -- pure post-processing.

Self-contained by design (per the one-script-per-assessment preference): it carries its own copies of
ci95 / save / the Okabe-Ito palette rather than importing ghana_figures.py, so this experiment's plotting
stands alone and is named for the training it depicts.

  weekly_nwp_skill_decay.png      -- HEADLINE: marginal value of the NWP forecast (lag+NWP over the
                                     NWP-free lag-only floor) vs lead 1..7, per component, 95% CI band
                                     across the 16 cities. Where does forecast weather stop adding value?
  weekly_nwp_nrmse_r2_vs_lead.png -- nRMSE and R2 vs lead for lag+NWP / lag-only / climatology, per
                                     component: the absolute picture behind the skill curve.

Error bands = 95% CI of the metric ACROSS the 16 cities (t-based, df = n_cities - 1).
Run:  python notebooks/weekly_nwp_perlead_decay_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------- paths / setup
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "ghana")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

TARGETS = ["GHI", "DNI", "DHI"]
LEADS = list(range(1, 8))
# colourblind-friendly (Okabe-Ito) -- same palette as ghana_figures.py for cross-doc consistency
C = {"lag_nwp": "#009E73", "lag_only": "#D55E00", "clim": "#666666",
     "smart": "#0072B2", "raw_nwp": "#CC79A7"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})

df = pd.read_csv(os.path.join(RES, "nwp_weekly.csv"))
pc = df[df.city != "ALL"]          # per-city rows (carry across-city spread)
alls = df[df.city == "ALL"]        # pooled-metric rows (one number per lead/model/target)


def ci95(series):
    """(mean, half-width of 95% CI) across cities."""
    a = np.asarray(series, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 2:
        return (a.mean() if n else np.nan), 0.0
    return a.mean(), stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


def _decay(metric, model, target):
    """per-lead (mean, ci95-halfwidth) of a per-city metric column, for one model+target."""
    ms, es = [], []
    for n in LEADS:
        d = pc[(pc.lead_days == n) & (pc.model == model) & (pc.target == target)]
        m, e = ci95(d[metric])
        ms.append(m); es.append(e)
    return np.array(ms), np.array(es)


def _pooled(metric, model, target):
    """per-lead pooled ('ALL') value of a metric, for one model+target."""
    out = []
    for n in LEADS:
        d = alls[(alls.lead_days == n) & (alls.model == model) & (alls.target == target)]
        out.append(d.iloc[0][metric] if len(d) else np.nan)
    return np.array(out)


# ================================================================= Figure 1 (headline)
# Marginal value of the NWP forecast: skill of lag+NWP over the lag-only floor, vs lead, per component.
def fig_skill_decay():
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True)
    x = np.array(LEADS)
    for ax, t in zip(axes, TARGETS):
        m, e = _decay("skill_vs_lagonly", "lag_nwp", t)
        ax.axhline(0, color="#222", lw=1.2)                       # the lag-only floor
        ax.plot(x, m, "-o", color=C["lag_nwp"], lw=2.2, ms=6, zorder=3,
                label="NWP over lag-only floor")
        ax.fill_between(x, m - e, m + e, color=C["lag_nwp"], alpha=0.18)
        # context: how much lag+NWP beats smart persistence (a second decaying reference)
        ms, es = _decay("skill_vs_smart", "lag_nwp", t)
        ax.plot(x, ms, "--s", color=C["smart"], lw=1.6, ms=4, alpha=0.85,
                label="lag+NWP over smart persistence")
        ax.set_title(t, fontweight="bold")
        ax.set_xlabel("Forecast lead (days ahead)")
        ax.set_xticks(x)
    axes[0].set_ylabel("Forecast skill  (1 − RMSE / RMSE$_{ref}$)")
    axes[0].text(7, 0.004, "lag-only floor", ha="right", va="bottom", fontsize=8, color="#222")
    axes[1].legend(loc="upper right", framealpha=0.95, fontsize=8.5)
    fig.suptitle("How far out does forecast weather keep adding value? Weekly NWP skill decay\n"
                 "marginal value of the +N-day NWP forecast over the lag-only floor · "
                 "band = 95% CI across 16 cities", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save(fig, "weekly_nwp_skill_decay.png")


# ================================================================= Figure 2
# Absolute picture: nRMSE (top) and R2 (bottom) vs lead for lag+NWP / lag-only / climatology, per comp.
def fig_nrmse_r2_vs_lead():
    lines = [("lag_nwp", "Lag + NWP", C["lag_nwp"], "-o"),
             ("lag_only", "Lag-only (astronomy + history)", C["lag_only"], "-s"),
             ("clim", "Climatology", C["clim"], "--^")]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.2), sharex=True)
    x = np.array(LEADS)
    for j, t in enumerate(TARGETS):
        ax_n, ax_r = axes[0][j], axes[1][j]
        for model, lab, col, style in lines:
            ax_n.plot(x, _pooled("nRMSE", model, t), style, color=col, lw=2, ms=5, label=lab)
            ax_r.plot(x, _pooled("R2", model, t), style, color=col, lw=2, ms=5, label=lab)
        ax_n.set_title(t, fontweight="bold")
        ax_r.set_xlabel("Forecast lead (days ahead)")
        ax_n.set_xticks(x); ax_r.set_xticks(x)
    axes[0][0].set_ylabel("nRMSE  (lower better)")
    axes[1][0].set_ylabel("R²  (higher better)")
    axes[0][2].legend(loc="upper left", framealpha=0.95, fontsize=8.5)
    fig.suptitle("Weekly forecast error and R² vs lead — lag+NWP relaxes toward the lag-only floor\n"
                 "pooled over 16 cities · all three stay above climatology across the week",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "weekly_nwp_nrmse_r2_vs_lead.png")


if __name__ == "__main__":
    fig_skill_decay()
    fig_nrmse_r2_vs_lead()
    print("done -> docs/figures/")
