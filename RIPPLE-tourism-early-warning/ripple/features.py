"""Forecast rows and the fifteen anchored features (Section 4.2 and Table 2 of the paper).

One row = (series, decision month, horizon h). A forecast made at the end of month s uses data up to
s only. The normal level of the target month uses data up to target - 12, so it is known at s for
every horizon up to twelve months. Columns starting with y_ or T_ are targets, never inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import in_covid

LOG085 = float(np.log(C.SHORTFALL_RATIO))

# The fifteen anchored features of RIPPLE's global members
ANCHORED = ["B_persist_yoy", "B_persist_yoy_mean3", "D_gap0", "D_gap_mean3", "B_gap_tau12",
            "B_yoy_tau12", "D_short_now", "D_yoy0", "D_yoy_mean3", "D_yoy_vol12", "h", "D_run",
            "D_since", "M_month_sin", "M_month_cos"]
# Growth features without any normal level (used by the machine-learning benchmarks)
GROWTH = ["D_yoy0", "D_yoy1", "D_yoy_mean3", "D_yoy_min6", "D_yoy_vol12", "B_yoy_tau12",
          "D_short_now", "D_run", "D_since", "h", "M_month_sin", "M_month_cos"]


def build_rows(lab: pd.DataFrame, panel: str, cluster: dict, delay: int = 0,
               horizons=C.HORIZONS, ratio: float = C.SHORTFALL_RATIO) -> pd.DataFrame:
    """All forecast rows of one panel. `delay` > 0 means the newest data are `delay` months old
    at the decision month (publication delay). `ratio` must match the ratio used for the labels
    (0.85 = a fall of 15 %; 0.70 and 0.50 are used for the severity levels)."""
    log_ratio = float(np.log(ratio))
    lab = lab.sort_values("month")
    idx = pd.date_range(lab.month.min(), lab.month.max() + pd.DateOffset(months=max(horizons) + delay),
                        freq="MS")
    wide = lambda c: lab.pivot(index="month", columns="series", values=c).reindex(idx).astype(float)
    Y, GAP, LA, LB, NN = wide("y"), wide("gap"), wide("label_A"), wide("label_B"), wide("N")
    rows = []
    for name in Y.columns:
        y = Y[name]
        ok = y.notna() & ~in_covid(idx) & (y > 0)
        ly = np.log(y.where(ok))
        yoy = ly - ly.shift(12)
        gap, la, lb = GAP[name], LA[name], LB[name]
        logN = np.log(NN[name])

        # length of the current run of shortfall months and months since the last one
        run, since = np.zeros(len(idx)), np.full(len(idx), 24.0)
        r, last = 0, None
        for i, v in enumerate(la.values):
            r = r + 1 if v == 1 else 0
            run[i] = r
            if v == 1:
                last = i
            since[i] = min(i - last, 24) if last is not None else 24.0

        base = pd.DataFrame(index=idx)
        base["D_yoy0"] = yoy
        base["D_yoy1"] = yoy.shift(1)
        base["D_yoy_mean3"] = yoy.rolling(3, min_periods=2).mean()
        base["D_yoy_min6"] = yoy.rolling(6, min_periods=3).min()
        base["D_yoy_vol12"] = yoy.rolling(12, min_periods=6).std()
        base["D_gap0"] = gap
        base["D_gap_mean3"] = gap.rolling(3, min_periods=2).mean()
        base["D_short_now"] = la
        base["D_run"] = run
        base["D_since"] = since
        base["state_A"] = la
        base["state_B"] = lb

        for h in horizons:
            lead = h + delay                       # months between the newest data and the target
            X = base.copy()
            X["h"] = h
            X["delay"] = delay
            X["s"] = idx
            X["origin"] = idx + pd.DateOffset(months=delay)
            target = idx + pd.DateOffset(months=lead)
            X["target"] = target
            # the target month one year earlier (known at s because lead <= 12)
            X["B_gap_tau12"] = gap.shift(12 - lead).values
            X["B_yoy_tau12"] = yoy.shift(12 - lead).values
            # Eq. 3: today's gap carried forward plus the known base effect of the target month
            X["B_persist_yoy"] = (gap + logN.shift(-lead) - ly.shift(12 - lead)).values
            X["B_persist_yoy_mean3"] = (base["D_gap_mean3"] + logN.shift(-lead) - ly.shift(12 - lead)).values
            X["M_month_sin"] = np.sin(2 * np.pi * target.month / 12)
            X["M_month_cos"] = np.cos(2 * np.pi * target.month / 12)
            # shortfall thresholds on log arrivals at the target, both known at s
            X["log_ratio"] = log_ratio
            X["K_thrA"] = (ly.shift(12 - lead) + log_ratio).values
            X["K_thrB"] = (logN.shift(-lead) + log_ratio).values
            # targets
            X["y_A"] = la.shift(-lead).values
            X["y_B"] = lb.shift(-lead).values
            X["T_yoy"] = yoy.shift(-lead).values
            X["T_gap"] = gap.shift(-lead).values
            X["series"] = name
            X["panel"] = panel
            X["cluster"] = f"{panel}:{cluster.get(name, name)}"
            rows.append(X.reset_index(drop=True))
    S = pd.concat(rows, ignore_index=True)
    return S[S.origin <= lab.month.max() + pd.DateOffset(months=delay)].reset_index(drop=True)


def all_rows(panels: dict, delay: int = 0, ratio: float = C.SHORTFALL_RATIO) -> pd.DataFrame:
    return pd.concat([build_rows(lab, name, cl, delay, ratio=ratio) for name, (lab, cl) in panels.items()],
                     ignore_index=True)


def fold(S: pd.DataFrame, year: int, ycol: str, delay: int = 0):
    """Training rows: targets already published at the start of `year`. Test rows: decisions in `year`."""
    cut = pd.Timestamp(f"{year - 1}-12-01") - pd.DateOffset(months=delay)
    train = S.index[(S.target <= cut) & S[ycol].notna()]
    test = S.index[(S.origin.dt.year == year) & S[ycol].notna()]
    return train, test
