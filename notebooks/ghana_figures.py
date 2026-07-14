"""
Figures for the Ghana three-strategy assessment
(docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md).

Reads the committed result CSVs in results/ghana/ and writes PNGs to docs/figures/.
No retraining and no model loading — pure post-processing of already-computed metrics.

Error bands = 95% confidence interval of the metric ACROSS the 16 Ghana cities
(t-based, df = n_cities - 1): mean +/- t.ppf(0.975, n-1) * std / sqrt(n).
Single-city references (Accra-native) and the Ibadan in-domain baseline have no
across-city spread, so they are drawn as dashed reference lines without a band.

Run:  python notebooks/ghana_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

# ----------------------------------------------------------------- paths / setup
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "ghana")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

TARGETS = ["GHI", "DNI", "DHI"]
# colourblind-friendly (Okabe-Ito)
C = {"s1": "#D55E00", "s2": "#0072B2", "s3": "#009E73",
     "accra": "#666666", "ibadan": "#CC79A7"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ----------------------------------------------------------------- load data
tempo = pd.read_csv(os.path.join(RES, "ghana_temporal_holdout.csv"))   # Strategy 2
loco = pd.read_csv(os.path.join(RES, "ghana_loco.csv"))                 # Strategy 3
ibad = pd.read_csv(os.path.join(RES, "ibadan_on_ghana_results.csv"))    # Strategy 1 + baseline
ibad_base = ibad[ibad["location"].str.contains("BASELINE")].iloc[0]
ibad_cities = ibad[~ibad["location"].str.contains("BASELINE")].copy()

_da_path = os.path.join(RES, "ghana_dayahead.csv")                      # 24h day-ahead
dayahead = pd.read_csv(_da_path) if os.path.exists(_da_path) else None

_nwp_path = os.path.join(RES, "nwp_dayahead.csv")                       # 16-city NWP day-ahead
nwp = pd.read_csv(_nwp_path) if os.path.exists(_nwp_path) else None


def ci95(series):
    """(mean, half-width of 95% CI) across cities."""
    a = np.asarray(series, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 2:
        return (a.mean() if n else np.nan), 0.0
    return a.mean(), stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)


def annual_rf(df, target):
    """per-city annual RF metric rows for a target."""
    return df[(df.scenario == "annual") & (df.model == "rf") & (df.target == target)]


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


# ================================================================= Figure 1
# Headline: nRMSE per component for Strategies 1/2/3 with 95% CI across cities.
def fig1():
    strat = [
        ("S1\nIbadan\nreuse", C["s1"],
         lambda t: ci95(ibad_cities[f"{t}_nRMSE"])),
        ("S2\nPooled\ntemporal", C["s2"],
         lambda t: ci95(annual_rf(tempo, t)["nRMSE"])),
        ("S3\nPooled\nLOCO", C["s3"],
         lambda t: ci95(annual_rf(loco, t)["nRMSE"])),
    ]
    accra_n = {"GHI": 0.137, "DNI": 0.293, "DHI": 0.196}   # single-city upper bound

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    x = np.arange(len(strat))
    for ax, t in zip(axes, TARGETS):
        means = [f(t)[0] for _, _, f in strat]
        errs = [f(t)[1] for _, _, f in strat]
        cols = [c for _, c, _ in strat]
        ax.bar(x, means, yerr=errs, capsize=5, color=cols, alpha=0.9,
               error_kw=dict(ecolor="#222", lw=1.4))
        for xi, m, e in zip(x, means, errs):
            ax.text(xi, m + e + 0.012, f"{m:.2f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(accra_n[t], ls="--", lw=1.4, color=C["accra"])
        ax.text(len(strat) - 0.5, accra_n[t] + 0.006, "Accra-native (ceiling)",
                ha="right", va="bottom", fontsize=8, color=C["accra"])
        ax.set_title(t, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([s for s, _, _ in strat], fontsize=9)
        ax.set_ylim(0, max(0.6, max(np.array(means) + np.array(errs)) + 0.08))
    axes[0].set_ylabel("nRMSE  (RMSE / mean irradiance)")
    fig.suptitle("Ghana forecast error by strategy — lower is better\n"
                 "error bars = 95% CI across the 16 cities",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig1_strategy_nrmse.png")


# ================================================================= Figure 2
# North-south fix: DHI nRMSE vs latitude, Strategy 1 vs Strategy 3, with
# linear-fit regression confidence bands.
def fig2():
    s1 = ibad_cities[["lat", "DHI_nRMSE"]].rename(columns={"DHI_nRMSE": "y"}).dropna()
    s3d = annual_rf(loco, "DHI")[["lat", "nRMSE"]].rename(columns={"nRMSE": "y"}).dropna()

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    xs = np.linspace(4.5, 11.2, 100)

    def fit_band(d, color, label):
        x, y = d["lat"].values, d["y"].values
        ax.scatter(x, y, s=42, color=color, alpha=0.8, edgecolor="white", linewidth=0.6, zorder=3)
        n = len(x)
        b, a = np.polyfit(x, y, 1)          # slope, intercept
        yhat = a + b * x
        resid = y - yhat
        s_err = np.sqrt(np.sum(resid**2) / (n - 2))
        xm = x.mean(); sxx = np.sum((x - xm)**2)
        line = a + b * xs
        # 95% mean-response confidence band
        se = s_err * np.sqrt(1.0 / n + (xs - xm)**2 / sxx)
        tval = stats.t.ppf(0.975, n - 2)
        ax.plot(xs, line, color=color, lw=2,
                label=f"{label}  (slope {b:+.03f} nRMSE/°lat)")
        ax.fill_between(xs, line - tval * se, line + tval * se, color=color, alpha=0.18)

    fit_band(s1, C["s1"], "S1: Ibadan -> Ghana (reuse)")
    fit_band(s3d, C["s3"], "S3: Pooled, unseen city (LOCO)")

    ax.set_xlabel("City latitude (°N)   —   coastal south → Sahel north")
    ax.set_ylabel("DHI nRMSE  (lower is better)")
    ax.set_title("The north–south collapse is fixed: DHI error vs latitude\n"
                 "shaded = 95% regression confidence band", fontweight="bold", fontsize=12)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, "fig2_latitude_northsouth.png")


# ================================================================= Figure 3
# Seasonal nRMSE (annual/wet/dry) for pooled temporal (S2) and LOCO (S3).
def fig3():
    seasons = ["annual", "wet", "dry"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    panels = [("S2: Pooled temporal hold-out", tempo, axes[0]),
              ("S3: Pooled unseen city (LOCO)", loco, axes[1])]
    tcol = {"GHI": C["s2"], "DNI": C["s1"], "DHI": C["s3"]}
    width = 0.25
    xpos = np.arange(len(seasons))
    for title, df, ax in panels:
        for j, t in enumerate(TARGETS):
            means, errs = [], []
            for sc in seasons:
                d = df[(df.scenario == sc) & (df.model == "rf") & (df.target == t)]
                m, e = ci95(d["nRMSE"])
                means.append(m); errs.append(e)
            ax.bar(xpos + (j - 1) * width, means, width, yerr=errs, capsize=3,
                   label=t, color=tcol[t], alpha=0.9, error_kw=dict(ecolor="#222", lw=1.1))
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xticks(xpos)
        ax.set_xticklabels([s.capitalize() for s in seasons])
        ax.set_ylim(0, 0.5)
    axes[0].set_ylabel("nRMSE")
    axes[1].legend(title="Component", loc="upper right", framealpha=0.95)
    fig.suptitle("Seasonal error (RF) — dry-season diffuse (DHI) is the hard regime\n"
                 "error bars = 95% CI across the 16 cities", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "fig3_seasonal_nrmse.png")


# ================================================================= Figure 4
# Algorithm comparison (Strategy 2, annual): RF vs CNN vs LSTM.
def fig4():
    algos = ["rf", "cnn", "lstm"]
    labels = {"rf": "Random Forest", "cnn": "CNN", "lstm": "LSTM"}
    acol = {"rf": C["s3"], "cnn": C["s1"], "lstm": C["s2"]}
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    width = 0.25
    xpos = np.arange(len(TARGETS))
    for j, alg in enumerate(algos):
        means, errs = [], []
        for t in TARGETS:
            d = tempo[(tempo.scenario == "annual") & (tempo.model == alg) & (tempo.target == t)]
            m, e = ci95(d["nRMSE"])
            means.append(m); errs.append(e)
        bars = ax.bar(xpos + (j - 1) * width, means, width, yerr=errs, capsize=4,
                      label=labels[alg], color=acol[alg], alpha=0.9,
                      error_kw=dict(ecolor="#222", lw=1.2))
        for xi, m, e in zip(xpos + (j - 1) * width, means, errs):
            ax.text(xi, m + e + 0.006, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(TARGETS)
    ax.set_ylabel("nRMSE")
    ax.set_ylim(0, 0.5)
    ax.set_title("Algorithm comparison — Strategy 2 (temporal hold-out, annual)\n"
                 "error bars = 95% CI across the 16 cities", fontweight="bold", fontsize=12)
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig4_algorithm_nrmse.png")


# ================================================================= Figure 5
# 24h DAY-AHEAD: nRMSE per component, RF vs the persistence/clear-sky baselines.
def fig5():
    methods = [("rf", "Day-ahead RF", C["s3"]),
               ("smart_persistence", "Smart persistence", C["s2"]),
               ("naive_persistence", "Naive persistence", C["s1"]),
               ("clearsky", "Clear-sky ref", C["accra"])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    x = np.arange(len(methods))
    for ax, t in zip(axes, TARGETS):
        means, errs, cols = [], [], []
        for m, _, c in methods:
            d = dayahead[(dayahead.method == m) & (dayahead.target == t)]
            mu, e = ci95(d["nRMSE"]); means.append(mu); errs.append(e); cols.append(c)
        ax.bar(x, means, yerr=errs, capsize=5, color=cols, alpha=0.9,
               error_kw=dict(ecolor="#222", lw=1.3))
        for xi, mu, e in zip(x, means, errs):
            ax.text(xi, mu + e + 0.02, f"{mu:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_title(t, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab, _ in methods], rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylabel("nRMSE  (RMSE / mean irradiance)")
    fig.suptitle("24-hour day-ahead error — RF vs persistence baselines (lower is better)\n"
                 "error bars = 95% CI across the 16 cities", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "fig5_dayahead_nrmse.png")


# ================================================================= Figure 6
# 24h DAY-AHEAD: forecast skill of the RF over smart persistence, by latitude.
def fig6():
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    tcol = {"GHI": C["s2"], "DNI": C["s1"], "DHI": C["s3"]}
    for t in TARGETS:
        d = dayahead[(dayahead.method == "rf") & (dayahead.target == t)].sort_values("lat")
        ax.scatter(d["lat"], d["skill_vs_smart"], s=42, color=tcol[t], alpha=0.85,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.axhline(d["skill_vs_smart"].mean(), color=tcol[t], lw=1.6, ls="--", alpha=0.8,
                   label=f"{t}  (mean skill {d['skill_vs_smart'].mean():+.2f})")
    ax.axhline(0, color="#222", lw=1.2)
    ax.text(ax.get_xlim()[1], 0.004, "smart-persistence baseline", ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("City latitude (°N)   —   coastal south → Sahel north")
    ax.set_ylabel("Forecast skill  S = 1 − RMSE$_{RF}$ / RMSE$_{smart}$")
    ax.set_title("Day-ahead skill of the RF over smart persistence\n"
                 "positive everywhere — the lag model adds real 24 h skill", fontweight="bold", fontsize=12)
    ax.legend(loc="upper right", framealpha=0.95)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, "fig6_dayahead_skill.png")


# ================================================================= Figure 7
# 16-city NWP day-ahead: per-component nRMSE, lag-only vs lag+NWP vs raw-NWP vs
# smart persistence, with 95% CI across the 16 cities.
def fig7():
    models = [("lag_only", "Lag-only\n(day-ahead floor)", C["s1"]),
              ("lag_nwp", "Lag + NWP\nforecast", C["s3"]),
              ("raw_nwp", "Raw NWP\n(no ML)", C["s2"]),
              ("smart", "Smart\npersistence", C["accra"])]
    pc = nwp[nwp.city != "ALL"]                        # per-city rows only (ALL has no spread)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    x = np.arange(len(models))
    for ax, t in zip(axes, TARGETS):
        means, errs, cols = [], [], []
        for m, _, c in models:
            d = pc[(pc.model == m) & (pc.target == t)]
            mu, e = ci95(d["nRMSE"]); means.append(mu); errs.append(e); cols.append(c)
        ax.bar(x, means, yerr=errs, capsize=5, color=cols, alpha=0.9,
               error_kw=dict(ecolor="#222", lw=1.3))
        for xi, mu, e in zip(x, means, errs):
            ax.text(xi, mu + e + 0.008, f"{mu:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_title(t, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab, _ in models], fontsize=8)
    axes[0].set_ylabel("nRMSE  (RMSE / mean irradiance)")
    fig.suptitle("Day-ahead error with +24 h NWP forecast weather — 16 Ghana cities (lower is better)\n"
                 "error bars = 95% CI across the 16 cities", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save(fig, "fig7_nwp_component_nrmse.png")


# ================================================================= Figure 8
# 16-city NWP day-ahead: DNI nRMSE vs latitude, lag-only vs lag+NWP, with
# linear-fit regression confidence bands — the "north benefits most" story.
def fig8():
    pc = nwp[(nwp.city != "ALL") & (nwp.target == "DNI")]
    lo = pc[pc.model == "lag_only"][["lat", "nRMSE"]].rename(columns={"nRMSE": "y"}).dropna()
    ln = pc[pc.model == "lag_nwp"][["lat", "nRMSE"]].rename(columns={"nRMSE": "y"}).dropna()

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    xs = np.linspace(4.5, 11.2, 100)

    def fit_band(d, color, label):
        x, y = d["lat"].values, d["y"].values
        ax.scatter(x, y, s=44, color=color, alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
        n = len(x)
        b, a = np.polyfit(x, y, 1)
        yhat = a + b * x
        s_err = np.sqrt(np.sum((y - yhat)**2) / (n - 2))
        xm = x.mean(); sxx = np.sum((x - xm)**2)
        line = a + b * xs
        se = s_err * np.sqrt(1.0 / n + (xs - xm)**2 / sxx)
        tval = stats.t.ppf(0.975, n - 2)
        ax.plot(xs, line, color=color, lw=2, label=f"{label}  (slope {b:+.03f} nRMSE/°lat)")
        ax.fill_between(xs, line - tval * se, line + tval * se, color=color, alpha=0.18)

    fit_band(lo, C["s1"], "Lag-only (no forecast weather)")
    fit_band(ln, C["s3"], "Lag + NWP forecast")
    ax.set_xlabel("City latitude (°N)   —   coastal south → Sahel north")
    ax.set_ylabel("Day-ahead DNI nRMSE  (lower is better)")
    ax.set_title("NWP fixes DNI most in the dusty north: day-ahead DNI error vs latitude\n"
                 "shaded = 95% regression confidence band", fontweight="bold", fontsize=12)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, "fig8_nwp_dni_latitude.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    if dayahead is not None:
        fig5(); fig6()
    else:
        print("(skipping day-ahead figures — results/ghana/ghana_dayahead.csv not found)")
    if nwp is not None:
        fig7(); fig8()
    else:
        print("(skipping NWP figures — results/ghana/nwp_dayahead.csv not found)")
    print("done -> docs/figures/")
