"""Read the dataset workbook into monthly tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def in_covid(month) -> np.ndarray:
    m = pd.to_datetime(month)
    return np.asarray((m >= pd.Timestamp(C.COVID_START)) & (m <= pd.Timestamp(C.COVID_END)))


def _monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={df.columns[0]: "month"})
    df["month"] = pd.to_datetime(df["month"]).dt.to_period("M").dt.to_timestamp()
    w = df.set_index("month").sort_index().astype(float)
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="MS"))


def load(path: str = C.DATA_FILE) -> dict:
    """Return the official and air panels as month x series tables, plus metadata.

    Air series are prefixed with 'AIR ' so that names never clash with official series.
    """
    x = pd.ExcelFile(path)
    official = _monthly(pd.read_excel(x, "Official_monthly"))
    air = _monthly(pd.read_excel(x, "Air_monthly"))
    air.columns = ["AIR " + c for c in air.columns]
    dest = pd.read_excel(x, "Air_destinations")
    dest["series"] = "AIR " + dest["destination"]
    shocks = pd.read_excel(x, "Documented_shocks")
    shocks.columns = ["shock_id", "start", "end", "series_affected", "hazard", "kind",
                      "strength", "description", "source"]
    shocks["start"] = pd.to_datetime(shocks["start"])
    shocks["end"] = pd.to_datetime(shocks["end"])
    return dict(official=official, air=air, air_meta=dest.set_index("series"), shocks=shocks)
