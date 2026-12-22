"""Rebuild the air arrivals of the 20 destinations from the DGCA city-pair statistics.

    python scripts/build_air_panel.py --out air_monthly.csv

Source: DGCA monthly domestic city-pair traffic, open compilation at
github.com/Vonter/india-aviation-traffic (ODbL 1.0), file aggregated/domestic/city.csv at the commit
below. Arrivals at a destination in a month = passengers flown into its airports from every other
Indian city. Of 25 candidate destinations, those with a median of at least 10,000 passengers a month
and at least 95 months of data are kept, plus Himachal Pradesh.
"""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

COMMIT = "e197170f131e43169620e4f8aa520350d4cbcba9"
URL = f"https://raw.githubusercontent.com/Vonter/india-aviation-traffic/{COMMIT}/aggregated/domestic/city.csv"

ALIASES = {
    "DABOLIM": "GOA", "GOA (DABOLIM, SOUTH GOA)": "GOA", "GOA (MOPA, NORTH GOA)": "GOA", "MOPA, GOA": "GOA",
    "DEHRA DUN": "DEHRADUN", "THIRUVANANTHAPURAM": "TRIVANDRUM", "COCHIN": "KOCHI",
    "MANGALORE (MANGALURU)": "MANGALORE", "AYODHYA INTERNATIONAL AIRPORT": "AYODHYA",
    "ALLAHABAD": "PRAYAGRAJ", "ALLAHABAD (PRAYAGRAJ)": "PRAYAGRAJ", "DEOGHAR AIRPORT": "DEOGHAR",
    "PONDICHERRY (PUDUCHERRY)": "PUDUCHERRY", "PONDICHERRY": "PUDUCHERRY",
}
# destination, airports, region cluster, type
CANDIDATES = [
    ("Kashmir (Srinagar)", ["SRINAGAR"], "JK", "mountain"),
    ("Ladakh (Leh)", ["LEH"], "JK", "mountain"),
    ("Jammu / Vaishno Devi", ["JAMMU"], "JK", "pilgrim"),
    ("Himachal (Kullu, Dharamsala, Shimla)", ["KULLU", "DHARAMSALA", "SHIMLA"], "HIM", "mountain"),
    ("Uttarakhand (Dehradun, Pantnagar)", ["DEHRADUN", "PANTNAGAR"], "HIM", "mountain"),
    ("Amritsar", ["AMRITSAR"], "NW", "pilgrim"),
    ("Udaipur", ["UDAIPUR"], "RJ", "heritage"),
    ("Jodhpur", ["JODHPUR"], "RJ", "heritage"),
    ("Jaisalmer", ["JAISALMER"], "RJ", "heritage"),
    ("Jaipur", ["JAIPUR"], "RJ", "heritage"),
    ("Varanasi", ["VARANASI"], "GANGA", "pilgrim"),
    ("Prayagraj", ["PRAYAGRAJ"], "GANGA", "pilgrim"),
    ("Gaya (Bodh Gaya)", ["GAYA"], "GANGA", "pilgrim"),
    ("Agra", ["AGRA"], "GANGA", "heritage"),
    ("Khajuraho", ["KHAJURAHO"], "CENTRAL", "heritage"),
    ("Aurangabad (Ajanta-Ellora)", ["AURANGABAD"], "CENTRAL", "heritage"),
    ("Shirdi", ["SHIRDI"], "CENTRAL", "pilgrim"),
    ("Tirupati", ["TIRUPATI"], "SOUTH", "pilgrim"),
    ("Madurai", ["MADURAI"], "SOUTH", "pilgrim"),
    ("Goa", ["GOA"], "WEST", "beach"),
    ("Kerala (Kochi, Trivandrum, Kozhikode, Kannur)", ["KOCHI", "TRIVANDRUM", "KOZHIKODE", "KANNUR"], "SOUTH", "beach"),
    ("Andaman (Port Blair)", ["PORT BLAIR"], "ISLAND", "beach"),
    ("Darjeeling-Sikkim (Bagdogra)", ["BAGDOGRA"], "NE", "mountain"),
    ("Manipur (Imphal)", ["IMPHAL"], "NE", "mixed"),
    ("Meghalaya (Shillong)", ["SHILLONG"], "NE", "mountain"),
]
ALWAYS = {"Himachal (Kullu, Dharamsala, Shimla)"}


def arrivals_by_city(src: str) -> pd.Series:
    if not os.path.exists(src):
        urllib.request.urlretrieve(URL, src)
    d = pd.read_csv(src)
    for c in ("City1", "City2"):
        d[c] = d[c].astype(str).str.strip().replace(ALIASES)
    d["month"] = pd.to_datetime(d.Year.astype(str) + "-" + d.Month.astype(str).str.zfill(2) + "-01")
    a = pd.concat([d.rename(columns={"City2": "city", "PaxToCity2": "pax"})[["city", "month", "pax"]],
                   d.rename(columns={"City1": "city", "PaxFromCity2": "pax"})[["city", "month", "pax"]]])
    return a.groupby(["city", "month"]).pax.sum()


def build(src: str) -> pd.DataFrame:
    A = arrivals_by_city(src)
    months = pd.date_range(A.index.get_level_values(1).min(), A.index.get_level_values(1).max(), freq="MS")
    reported = set(A.index.get_level_values(1))
    cols = {}
    for name, airports, _, _ in CANDIDATES:
        s = sum(A.xs(ap, level=0).reindex(months).fillna(0.0) if ap in A.index.get_level_values(0)
                else pd.Series(0.0, index=months) for ap in airports)
        s[[m not in reported for m in months]] = np.nan     # months missing from the source
        s[s <= 0] = np.nan                                  # no service is not zero demand
        cols[name] = s
    W = pd.DataFrame(cols)
    keep = [c for c in W if (W[c].median() >= 10000 and W[c].count() >= 95) or c in ALWAYS]
    return W[keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dgca_domestic_city.csv")
    ap.add_argument("--out", default="air_monthly.csv")
    a = ap.parse_args()
    W = build(a.src)
    W.index.name = "month"
    W.to_csv(a.out)
    print(f"{W.shape[1]} destinations kept:", ", ".join(W.columns))
