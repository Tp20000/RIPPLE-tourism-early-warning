"""Settings used in the paper. Change them here, not inside the modules."""

DATA_FILE = "data/RIPPLE_India_tourism_dataset.xlsx"

# A month is a shortfall when arrivals are at or below 85 % of the reference.
SHORTFALL_RATIO = 0.85
# An episode ends when arrivals are back to 95 % of the normal level.
RECOVERY_RATIO = 0.95

# COVID-19 is treated as a structural break. These months are never scored or used as targets.
COVID_START, COVID_END = "2020-03-01", "2022-03-01"

# Normal level (Eq. 1 of the paper)
NORMAL_YEARS = 3          # same calendar month in the three most recent valid years
GROWTH_PAIRS = 4          # up to four annual growth rates of complete 12-month totals
GROWTH_MIN, GROWTH_MAX = -0.05, 0.15

# Rolling-origin evaluation
TEST_YEARS = list(range(2014, 2027))
HORIZONS = (1, 2, 3)

# Alert levels on the label-A probability
WATCH, ACT = 0.15, 0.30

# Official series used in the model and their region cluster
OFFICIAL_CLUSTER = {
    "Kashmir Domestic": "JK", "Kashmir Foreign": "JK", "Jammu Domestic": "JK",
    "Vaishno Devi Yatris": "JK", "Himachal Pradesh Domestic": "HP",
    "Himachal Pradesh Foreign": "HP", "Rajasthan Domestic": "RJ", "Rajasthan Foreign": "RJ",
    "Kerala Domestic": "KL", "Kerala Foreign": "KL", "India Foreign Tourist Arrivals": "IN",
}


def segment(series: str) -> str:
    """Visitor segment of an official series (used to group recovery norms)."""
    if "Vaishno" in series:
        return "pilgrim"
    if series.startswith("India"):
        return "national"
    return "foreign" if series.endswith("Foreign") else "domestic"
