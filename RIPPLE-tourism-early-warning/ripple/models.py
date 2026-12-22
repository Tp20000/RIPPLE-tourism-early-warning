"""RIPPLE's members, the pool, and the simple and statistical comparison models.

Every model has fit(D, ycol) and predict(D) -> probability of a shortfall, where D is a table of
forecast rows from features.build_rows and ycol is 'y_A' or 'y_B'.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ANCHORED, GROWTH

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def pool(probabilities) -> np.ndarray:
    """Equal-weight average on the log-odds scale (Eq. 4 of the paper)."""
    z = np.mean([logit(p) for p in probabilities], axis=0)
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ global members
def make_logistic(seed=0):
    # L2 logistic regression on standardised features, missing values imputed with indicators
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))


def make_forest(seed=0):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestClassifier(500, min_samples_leaf=5, max_features="sqrt",
                                                n_jobs=2, random_state=seed))


def make_lightgbm(seed=0):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=250, num_leaves=7, min_child_samples=40, colsample_bytree=0.5,
                              learning_rate=0.03, reg_lambda=5, subsample=0.8, subsample_freq=1,
                              random_state=seed, verbose=-1)


def make_xgboost(seed=0):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.5, reg_lambda=5, min_child_weight=5,
                             random_state=seed, n_jobs=2, verbosity=0)


class Classifier:
    """Any scikit-learn style classifier on a fixed list of columns."""

    def __init__(self, maker, cols=ANCHORED, seed=0):
        self.maker, self.cols, self.seed = maker, list(cols), seed

    def fit(self, D, ycol):
        X = D[self.cols].astype(float)
        self.use = [c for c in self.cols if X[c].notna().sum() >= 20]
        self.model = self.maker(self.seed)
        self.model.fit(X[self.use], D[ycol].astype(int).values)
        return self

    def predict(self, D):
        return self.model.predict_proba(D[self.use].astype(float))[:, 1]


class ClassifierPool:
    """Logistic regression, random forest and LightGBM pooled with equal weights."""

    def __init__(self, cols=ANCHORED, seed=0):
        self.members = [Classifier(m, cols, seed) for m in (make_logistic, make_forest, make_lightgbm)]

    def fit(self, D, ycol):
        for m in self.members:
            m.fit(D, ycol)
        return self

    def predict(self, D):
        return pool([m.predict(D) for m in self.members])


# ------------------------------------------------------------------ simple benchmarks
class BaseRate:
    def fit(self, D, ycol):
        self.rate = float(D[ycol].mean())
        return self

    def predict(self, D):
        return np.full(len(D), self.rate)


class Persistence:
    """Shortfall rate in training given the current state (in shortfall or not) and the horizon."""

    def fit(self, D, ycol):
        self.col = "state_B" if ycol == "y_B" else "state_A"
        d = pd.DataFrame(dict(s=D[self.col].fillna(-1).values, h=D.h.values, y=D[ycol].values))
        self.table = d.groupby(["s", "h"]).y.mean().to_dict()
        self.rate = float(D[ycol].mean())
        return self

    def predict(self, D):
        keys = zip(D[self.col].fillna(-1).values, D.h.values)
        return np.array([self.table.get(k, self.rate) for k in keys])


class SeasonalNaive:
    """Seasonal random walk: today's year-on-year change (label A) or gap to normal (label B)
    persists. The probability comes from the spread of past h-step changes, pooled over series.
    With ar=True a pooled AR(1) on the same quantity replaces the random walk."""

    def __init__(self, ar=False):
        self.ar = ar

    def fit(self, D, ycol):
        self.x, self.t = ("D_gap0", "T_gap") if ycol == "y_B" else ("D_yoy0", "T_yoy")
        self.rate = float(D[ycol].mean())
        self.par = {}
        for h, g in D.groupby("h"):
            g = g[[self.x, self.t]].dropna()
            if len(g) < 30:
                continue
            a, b = 0.0, 1.0
            if self.ar:
                b, a = np.polyfit(g[self.x].clip(-2, 2), g[self.t].clip(-2, 2), 1)
            res = np.sort((g[self.t] - (a + b * g[self.x])).values)
            self.par[h] = (a, b, res)
        return self

    def predict(self, D):
        p = np.full(len(D), self.rate)
        x, hh, lr = D[self.x].values, D.h.values, D.log_ratio.values
        for i in range(len(D)):
            if hh[i] in self.par and x[i] == x[i]:
                a, b, res = self.par[hh[i]]
                p[i] = np.searchsorted(res, lr[i] - (a + b * x[i]), side="right") / len(res)
        return p


# ------------------------------------------------------------------ local members
def _history(y: pd.Series, s, maxlen=120, minlen=36):
    """Log arrivals up to s, after the last gap, at most `maxlen` months."""
    h = np.log(y.loc[:s].where(y.loc[:s] > 0)).interpolate(limit=2, limit_area="inside")
    v = h.values
    if len(v) == 0 or np.isnan(v[-1]):
        return None
    gaps = np.where(np.isnan(v))[0]
    v = v[gaps[-1] + 1:] if len(gaps) else v
    v = v[-maxlen:]
    return v if len(v) >= minlen else None


def ets_forecasts(panels: dict, rows: pd.DataFrame, cache_file: str, max_lead=9, log=print) -> dict:
    """Damped-trend additive ETS on log arrivals, one fit per (series, decision month).
    Results are cached in `cache_file`, so an interrupted run continues where it stopped."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    cache = pd.read_pickle(cache_file) if os.path.exists(cache_file) else {}
    need = rows[["panel", "series", "s"]].drop_duplicates()
    todo = [r for r in need.itertuples(index=False) if (r.series, pd.Timestamp(r.s)) not in cache]
    ys = {n: lab.pivot(index="month", columns="series", values="y") for n, (lab, _) in panels.items()}
    for i, r in enumerate(todo):
        y = ys[r.panel][r.series].dropna(how="all").astype(float).asfreq("MS")
        v = _history(y, r.s)
        res = None
        if v is not None:
            try:
                warnings.simplefilter("ignore")
                vs = pd.Series(v, index=pd.date_range(end=pd.Timestamp(r.s), periods=len(v), freq="MS"))
                fit = ETSModel(vs, error="add", trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=12).fit(disp=False, maxiter=200)
                fr = fit.get_prediction(start=len(v), end=len(v) + max_lead - 1).summary_frame(alpha=0.3173)
                sd = np.maximum((fr["pi_upper"].values - fr["pi_lower"].values) / 2, 1e-3)
                res = (fr["mean"].values, sd)
            except Exception:
                res = None
        cache[(r.series, pd.Timestamp(r.s))] = res
        if (i + 1) % 500 == 0:
            pd.to_pickle(cache, cache_file)
            log(f"  ETS {i + 1}/{len(todo)}")
    pd.to_pickle(cache, cache_file)
    return cache


class ForecastMember:
    """Turns a cached forecast distribution of log arrivals into a shortfall probability,
    P(log y <= log 0.85 + log reference). kind='normal' for ETS (mean, sd); kind='quantile' for
    Chronos-2 (levels, quantiles). Without a forecast (short or broken history) the seasonal
    random walk is used instead."""

    def __init__(self, cache: dict, kind="normal"):
        self.cache, self.kind = cache, kind

    def fit(self, D, ycol):
        self.thr = "K_thrB" if ycol == "y_B" else "K_thrA"
        self.fallback = SeasonalNaive().fit(D, ycol)
        return self

    def predict(self, D):
        p = self.fallback.predict(D)
        thr = D[self.thr].values
        for i, (se, s, h, d) in enumerate(zip(D.series.values, D.s.values, D.h.values, D.delay.values)):
            c = self.cache.get((se, pd.Timestamp(s)))
            if c is None or thr[i] != thr[i]:
                continue
            j = int(h + d) - 1
            if self.kind == "normal":
                if j < len(c[0]):
                    p[i] = norm.cdf((thr[i] - c[0][j]) / c[1][j])
            else:
                levels, q = c
                if j < q.shape[0]:
                    p[i] = float(np.interp(thr[i], q[j], levels, left=levels[0] / 2,
                                           right=1 - (1 - levels[-1]) / 2))
        return np.clip(p, EPS, 1 - EPS)


class RIPPLE:
    """The proposed model: three global classifiers on the anchored features and the local
    forecasters (ETS, and Chronos-2 given the normal level when its forecasts are available),
    pooled with equal weights on the log-odds scale."""

    def __init__(self, ets_cache: dict, chronos_cache: dict | None = None, seed=0):
        self.members = [Classifier(m, ANCHORED, seed) for m in (make_logistic, make_forest, make_lightgbm)]
        self.members.append(ForecastMember(ets_cache, "normal"))
        if chronos_cache is not None:
            self.members.append(ForecastMember(chronos_cache, "quantile"))

    def fit(self, D, ycol):
        for m in self.members:
            m.fit(D, ycol)
        return self

    def predict(self, D):
        return pool([m.predict(D) for m in self.members])


def benchmarks(ets_cache: dict | None = None) -> dict:
    """Comparison models that run on a laptop CPU in a few minutes."""
    R = {
        "Base rate": lambda: BaseRate(),
        "Naive (persistence)": lambda: Persistence(),
        "Seasonal naive": lambda: SeasonalNaive(),
        "Seasonal AR(1)": lambda: SeasonalNaive(ar=True),
        "Logistic regression + random forest + LightGBM (growth features)": lambda: ClassifierPool(GROWTH),
        "XGBoost (growth features)": lambda: Classifier(make_xgboost, GROWTH),
        "Logistic regression (anchored)": lambda: Classifier(make_logistic),
        "Random forest (anchored)": lambda: Classifier(make_forest),
        "LightGBM (anchored)": lambda: Classifier(make_lightgbm),
    }
    if ets_cache is not None:
        R["ETS"] = lambda: ForecastMember(ets_cache, "normal")
    return R
