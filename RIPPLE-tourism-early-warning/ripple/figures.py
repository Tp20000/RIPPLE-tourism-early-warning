"""Figures of the paper, drawn from stored predictions and the label panels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C

# Okabe-Ito colours (safe for colour-blind readers); line style and marker repeat the identity
STYLE = {
    "RIPPLE": dict(color="#0072B2", lw=2.0, ls="-", marker="o", ms=4),
    "Hierarchical attention LSTM (Verma et al., 2026)": dict(color="#D55E00", lw=1.5, ls="--", marker="s", ms=3.5),
    "Seasonal naive": dict(color="#009E73", lw=1.5, ls=":", marker="^", ms=3.5),
}
SHORT = {"Hierarchical attention LSTM (Verma et al., 2026)": "Hierarchical attention LSTM (Verma et al., 2026)"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                     "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})


def by_year(P: dict, models, out):
    """PR-AUC per test year for each label (Figure 3)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, lb, title in zip(axes, "AB", ["Label A (against last year)", "Label B (against the normal level)"]):
        D = P[lb]
        D = D.assign(year=pd.to_datetime(D.origin).dt.year)
        for m in models:
            g = D[D.model == m]
            yr = g.groupby("year").apply(lambda x: average_precision_score(x.y, x.p) if x.y.sum() >= 5 and len(x) >= 100 else np.nan)
            yr = yr.reindex(range(2014, 2027))
            ax.plot(yr.index, yr.values, label=SHORT.get(m, m), **STYLE[m])
        ax.axvspan(2019.5, 2022.5, color="#eeeeee", zorder=0)
        ax.text(2021, 0.04, "COVID-19\n(masked)", ha="center", fontsize=7, color="#666666")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("test year")
        ax.set_ylim(0, 1)
        ax.set_xticks([2014, 2016, 2018, 2020, 2022, 2024, 2026])
    axes[0].set_ylabel("PR-AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def by_destination(P: dict, rival, out, min_shortfalls=3):
    """PR-AUC of RIPPLE against a rival for every destination series (Figure 4). Returns the counts."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    counts = {}
    for ax, lb, title in zip(axes, "AB", ["Label A", "Label B"]):
        D = P[lb]
        rows = []
        for (panel, s), g in D[D.model == "RIPPLE"].groupby(["panel", "series"]):
            if g.y.sum() < min_shortfalls:
                continue
            r = D[(D.model == rival) & (D.series == s)]
            rows.append((panel, s, average_precision_score(g.y, g.p), average_precision_score(r.y, r.p)))
        T = pd.DataFrame(rows, columns=["panel", "series", "ripple", "rival"])
        wins = int((T.ripple > T.rival).sum())
        counts[lb] = (wins, len(T))
        for panel, mk, col in [("official", "o", "#0072B2"), ("air", "^", "#56B4E9")]:
            t = T[T.panel == panel]
            ax.scatter(t.rival, t.ripple, marker=mk, s=26, color=col, edgecolor="white", linewidth=0.6,
                       label="official series" if panel == "official" else "air destinations", zorder=3)
        ax.plot([0, 1], [0, 1], color="#888888", lw=0.8, ls="--", zorder=1)
        ax.fill_between([0, 1], [0, 1], [1, 1], color="#0072B2", alpha=0.05, zorder=0)
        ax.text(0.04, 0.93, f"RIPPLE higher at {wins} of {len(T)} series", fontsize=8, va="top")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("PR-AUC, hierarchical attention LSTM")
        ax.set_ylabel("PR-AUC, RIPPLE")
    axes[1].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return counts


def cases(PA: pd.DataFrame, panels: dict, cases_spec, rival, out):
    """One-month-ahead probability of a label-A shortfall around documented shocks (Figure 5)."""
    fig, axes = plt.subplots(len(cases_spec), 1, figsize=(7.2, 2.2 * len(cases_spec)))
    axes = np.atleast_1d(axes)
    lab = pd.concat([p[0] for p in panels.values()])
    for ax, (series, title, start, end, shock) in zip(axes, cases_spec):
        L = lab[(lab.series == series) & (lab.month >= start) & (lab.month <= end)]
        for _, r in L[L.label_A == 1].iterrows():
            ax.axvspan(r.month - pd.Timedelta(days=14), r.month + pd.Timedelta(days=14), color="#F0B37E",
                       alpha=0.55, lw=0, zorder=0)
        for m in ["RIPPLE", rival]:
            g = PA[(PA.model == m) & (PA.series == series) & (PA.h == 1)]
            g = g[(g.target >= start) & (g.target <= end)].sort_values("target")
            st = dict(STYLE[m])
            st["ms"] = 0
            ax.plot(g.target, g.p, label=SHORT.get(m, m), **st)
        ax.axvline(pd.Timestamp(shock), color="black", lw=1)
        ax.axhline(C.ACT, color="#555555", lw=0.7, ls=":")
        ax.axhline(C.WATCH, color="#999999", lw=0.7, ls=":")
        tr = ax.get_yaxis_transform()
        ax.text(1.005, C.ACT, "ACT", transform=tr, fontsize=6.5, va="center", color="#555555")
        ax.text(1.005, C.WATCH, "WATCH", transform=tr, fontsize=6.5, va="center", color="#777777")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(shortfall)")
        ax.set_title(title, fontsize=9, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color="#F0B37E", alpha=0.55))
    l.append("observed shortfall month")
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def base_effects(panel: pd.DataFrame, series, start, end, out):
    """Arrivals, last year's value and the normal level, with the months labelled as shortfalls (Figure 2)."""
    g = panel[(panel.series == series) & (panel.month >= start) & (panel.month <= end)]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 3.6), height_ratios=[3, 1], sharex=True)
    ax.plot(g.month, g.y / 1e3, color="black", lw=1.6, marker="o", ms=3, label="arrivals $y_t$")
    ax.plot(g.month, g.y_ly / 1e3, color="#666666", lw=1.2, ls="--", label="same month last year $y_{t-12}$")
    ax.plot(g.month, g.N / 1e3, color="#0072B2", lw=1.6, label="normal level $N_t$")
    ax.set_yscale("log")
    ticks = [15, 20, 30, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("air arrivals (thousand)")
    ax.legend(fontsize=7.5, loc="upper left")
    peak = g.loc[g.y.idxmax()]
    ax.annotate("Maha Kumbh\n(Jan-Feb 2025)", xy=(peak.month, peak.y / 1e3), xytext=(40, -10),
                textcoords="offset points", fontsize=7, color="#444444",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7))
    for k, (lbl, col) in enumerate([("label_A", "#E69F00"), ("label_B", "#0072B2")]):
        m = g[g[lbl] == 1].month
        ax2.scatter(m, np.full(len(m), 1 - k), marker="s", s=30, color=col)
    ax2.set_yticks([1, 0])
    ax2.set_yticklabels(["Label A", "Label B"])
    ax2.set_ylim(-0.6, 1.6)
    ax2.grid(False)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
