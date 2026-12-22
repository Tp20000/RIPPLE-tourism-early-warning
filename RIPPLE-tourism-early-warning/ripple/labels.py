"""Normal level, shortfall labels and shortfall episodes (Section 4.1 of the paper).

Label A: y_t <= 0.85 * y_{t-12}   (the usual year-on-year rule)
Label B: y_t <= 0.85 * N_t        (15 % below the destination's normal level)

N_t is the median of the same calendar month in the three most recent valid years, each moved
forward by a robust annual growth rate. Every value that enters N_t is at least twelve months old,
so N_t is known a year in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import in_covid


def normal_level(y: pd.Series, k_years: int = C.NORMAL_YEARS, max_back: int = 8,
                 growth_pairs: int = C.GROWTH_PAIRS, gmin: float = C.GROWTH_MIN,
                 gmax: float = C.GROWTH_MAX) -> pd.Series:
    """N_t for every month of a monthly series (index = first day of the month)."""
    y = y.astype(float)
    idx = y.index
    ok = (y.notna() & ~in_covid(idx) & (y > 0)).values
    logy = np.where(ok, np.log(np.where(ok, y.values, 1.0)), np.nan)

    # log of complete, COVID-free 12-month totals
    clean = pd.Series(np.where(ok, y.values, np.nan), index=idx)
    complete = (pd.Series(ok.astype(float), index=idx).rolling(12).sum() == 12).values
    total12 = np.where(complete, np.log(clean.rolling(12).sum().values), np.nan)

    # after the COVID break only post-break years are used
    post = idx > pd.Timestamp(C.COVID_END)
    first_post = int(np.argmax(post)) if post.any() else 0

    out = np.full(len(idx), np.nan)
    for i in range(len(idx)):
        lo = first_post if post[i] else 0
        vals, lags = [], []
        for k in range(1, max_back + 1):
            j = i - 12 * k
            if j < lo:
                break
            if not np.isnan(logy[j]):
                vals.append(logy[j])
                lags.append(k)
                if len(vals) == k_years:
                    break
        if not vals:
            continue
        growth = []
        for k in range(1, max_back + 1):
            a, b = i - 12 * k, i - 12 * (k + 1)
            if b - 11 < lo:
                break
            if not (np.isnan(total12[a]) or np.isnan(total12[b])):
                growth.append(total12[a] - total12[b])
                if len(growth) >= growth_pairs:
                    break
        gamma = float(np.clip(np.median(growth), gmin, gmax)) if growth else 0.0
        out[i] = np.median([v + k * gamma for v, k in zip(vals, lags)])
    return pd.Series(np.exp(out), index=idx)


def label_panel(wide: pd.DataFrame, extend: int = 3, ratio: float = C.SHORTFALL_RATIO,
                **normal_kw) -> pd.DataFrame:
    """Long table with y, last year's value, N, the gap log(y/N) and labels A and B.

    The table runs `extend` months past each series' last value, so that N is available for the
    months a live forecast is made for.
    """
    parts = []
    for name in wide.columns:
        y = wide[name]
        first, last = y.first_valid_index(), y.last_valid_index()
        if first is None:
            continue
        y = y.loc[first:last]
        if extend:
            y = y.reindex(pd.date_range(first, last + pd.DateOffset(months=extend), freq="MS"))
        N = normal_level(y, **normal_kw)
        d = pd.DataFrame({"series": name, "month": y.index, "y": y.values,
                          "y_ly": y.shift(12).values, "N": N.values})
        d["covid"] = in_covid(d.month)
        ly_ok = d.y_ly.notna() & ~in_covid(d.month - pd.DateOffset(months=12))
        okA = d.y.notna() & ly_ok & ~d.covid & (d.y_ly > 0)
        d["label_A"] = np.where(okA, (d.y <= ratio * d.y_ly).astype(float), np.nan)
        okB = d.y.notna() & d.N.notna() & ~d.covid
        d["gap"] = np.where(okB & (d.y > 0), np.log(d.y.clip(lower=1) / d.N), np.nan)
        d["label_B"] = np.where(okB, (d.y <= ratio * d.N).astype(float), np.nan)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def identity_error(panel: pd.DataFrame) -> float:
    """Largest error of Eq. 3: log(y/y_ly) = gap + (log N - log y_ly). Should be ~1e-15."""
    d = panel.dropna(subset=["y", "y_ly", "N", "gap"])
    d = d[(d.y > 0) & (d.y_ly > 0)]
    lhs = np.log(d.y / d.y_ly)
    rhs = d.gap + (np.log(d.N) - np.log(d.y_ly))
    return float(np.abs(lhs - rhs).max())


def episodes(panel: pd.DataFrame, label: str = "label_B") -> pd.DataFrame:
    """Shortfall episodes. An episode starts at the first shortfall month after a normal month and
    ends at the first month with arrivals back to 95 % of normal. It is censored when the data end
    or the COVID mask begins before recovery."""
    rows = []
    for s, g in panel.sort_values("month").groupby("series"):
        g = g.reset_index(drop=True)
        lab = g[label].values
        back = (g.y >= C.RECOVERY_RATIO * g.N).values
        i = 1
        while i < len(g):
            if not (lab[i] == 1 and lab[i - 1] == 0):
                i += 1
                continue
            onset, j, rec, censored = i, i + 1, None, False
            while j < len(g):
                if g.covid.iloc[j] or np.isnan(g.gap.iloc[j]):
                    censored = True
                    break
                if back[j]:
                    rec = j
                    break
                j += 1
            if rec is None:
                censored = True
            stop = rec if rec is not None else j
            seg = g.gap.iloc[onset:max(stop, onset + 1)].values
            rows.append(dict(series=s, onset=g.month.iloc[onset],
                             recovered=g.month.iloc[rec] if rec is not None else pd.NaT,
                             duration=int(stop - onset), censored=bool(censored),
                             depth=float(np.nanmin(seg)) if np.isfinite(seg).any() else np.nan))
            i = stop + 1
    return pd.DataFrame(rows)


def build_panels(data: dict, extend: int = 3, **kw) -> dict:
    """Label panels for both data sources: {'official': (table, clusters), 'air': (table, clusters)}."""
    off = label_panel(data["official"][list(C.OFFICIAL_CLUSTER)], extend, **kw)
    air = label_panel(data["air"], extend, **kw)
    meta = data["air_meta"]
    air = air.merge(meta[["cluster", "type", "airports"]], left_on="series", right_index=True)
    return {"official": (off, dict(C.OFFICIAL_CLUSTER)),
            "air": (air, meta["cluster"].to_dict())}
