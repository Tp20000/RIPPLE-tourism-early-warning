"""Decision layer (Section 4.4 of the paper): when to act, how severe, how long, why and what to do."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ACTIONS = {
    "security": ("Safety and confidence",
                 "joint security briefing and visible safety measures; coordination on travel advisories; "
                 "flexible rebooking and cancellation waivers; marketing to steady segments such as pilgrims "
                 "and repeat domestic visitors; a daily situation summary for operators"),
    "natural": ("Access restoration and reopening",
                "restore road and air access first; publish live route status; insurance and rebooking support; "
                "an 'open for business' campaign as soon as access returns; preparation before the next monsoon"),
    "health": ("Health assurance",
               "health protocols and certification for hotels and transport; messages to low-risk segments; "
               "short-term liquidity support for small businesses"),
    "access": ("Connectivity and mobility",
               "work with airlines and railways on capacity and route incentives; alternative routes; clear advisories"),
    "persistence": ("Recovery management",
                    "sustained recovery marketing; cash-flow support such as loan moratoria or tax relief; "
                    "staff retention; monthly review"),
    "base effect": ("Monitor", "no action beyond monitoring; the fall is relative to an unusually strong previous year"),
    "none found": ("Check news and the event calendar", "look for a cause before acting"),
}
HAZARD_TO_DRIVER = {"Unrest": "security", "Security": "security", "Flood": "natural", "Landslide": "natural",
                    "Epidemic": "health", "Pandemic": "health", "Airline exit": "access", "Policy": "access"}

# Which shocks in the catalogue concern which air destinations
AIR_REGION = {"Kashmir": "AIR Kashmir (Srinagar)", "Vaishno Devi": "AIR Jammu / Vaishno Devi",
              "Jammu": "AIR Jammu / Vaishno Devi", "Himachal": "AIR Himachal (Kullu, Dharamsala, Shimla)",
              "Kerala": "AIR Kerala (Kochi, Trivandrum, Kozhikode, Kannur)", "Rajasthan": "AIR Jodhpur"}


def alert(p15: float) -> str:
    return "ACT" if p15 >= C.ACT else ("WATCH" if p15 >= C.WATCH else "NORMAL")


def ordered(p15, p30, p50):
    """A deeper fall can never be more likely than a smaller one."""
    p30 = np.minimum(p30, p15)
    p50 = np.minimum(p50, p30)
    return p15, p30, p50


def risk_level(p15: float, p30: float, p50: float) -> str:
    p15, p30, p50 = ordered(p15, p30, p50)
    if p50 >= 0.2:
        return "Severe"
    if p30 >= 0.3:
        return "High"
    if p15 >= 0.3:
        return "Moderate"
    if p15 >= 0.15:
        return "Watch"
    return "Low"


def kaplan_meier(eps: pd.DataFrame, by) -> pd.DataFrame:
    """Median duration and share of episodes recovered within 3 and 12 months, per group."""
    rows = []
    for k, g in eps.groupby(by):
        d, cens = g.duration.values, g.censored.values
        times = np.sort(np.unique(d[~cens]))
        surv, s = {}, 1.0
        for t in times:
            s *= 1 - ((d == t) & ~cens).sum() / (d >= t).sum()
            surv[t] = s
        S_at = lambda m: min([v for t, v in surv.items() if t <= m], default=1.0)
        median = next((t for t in times if surv[t] <= 0.5), np.nan)
        rows.append(dict(group=k, episodes=len(g), censored=int(cens.sum()), median_months=median,
                         within_3=1 - S_at(3), within_12=1 - S_at(12)))
    return pd.DataFrame(rows)


def shock_driver(series: str, data_month, shocks: pd.DataFrame) -> str | None:
    """A documented shock at the destination in the last three data months, if any."""
    lo = pd.Timestamp(data_month) - pd.DateOffset(months=2)
    for _, r in shocks.iterrows():
        if r.end < lo or r.start > pd.Timestamp(data_month):
            continue
        affected = [a.strip() for a in str(r.series_affected).split(",")]
        hit = series in affected or any(AIR_REGION.get(k) == series and k.lower() in str(r.series_affected).lower()
                                        for k in AIR_REGION)
        if hit:
            return HAZARD_TO_DRIVER.get(r.hazard, "access")
    return None


def driver(series, data_month, in_shortfall, p15_A, p15_B, shocks) -> str:
    d = shock_driver(series, data_month, shocks)
    if d:
        return d
    if in_shortfall:
        return "persistence"
    if p15_A >= C.WATCH and p15_B < C.WATCH:
        return "base effect"
    return "none found"


def bulletin(live: pd.DataFrame, shocks: pd.DataFrame) -> pd.DataFrame:
    """One line per series: highest label-A probability over the next three months, alert, risk level,
    likely driver and action package. `live` holds columns series, data_month, h, in_shortfall,
    P15_A, P15_B, P30_A, P50_A."""
    rows = []
    for s, g in live.groupby("series"):
        top = g.loc[g.P15_A.idxmax()]
        dr = driver(s, top.data_month, bool(top.in_shortfall), top.P15_A, g.P15_B.max(), shocks)
        a = alert(top.P15_A)
        rows.append(dict(series=s, data_month=top.data_month, alert=a,
                         risk_level=risk_level(top.P15_A, top.P30_A, top.P50_A) if a != "NORMAL" else "Low",
                         P=top.P15_A, h=int(top.h), driver=dr if a != "NORMAL" else "",
                         package=ACTIONS[dr][0] if a != "NORMAL" else ""))
    order = {"ACT": 0, "WATCH": 1, "NORMAL": 2}
    out = pd.DataFrame(rows)
    return out.sort_values(["alert", "P"], key=lambda c: c.map(order) if c.name == "alert" else -c)
