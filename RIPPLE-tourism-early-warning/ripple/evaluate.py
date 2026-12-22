"""Rolling-origin runs, scores and significance tests (Section 5 of the paper)."""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config as C
from .features import fold

KEY = ["series", "origin", "h"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _file(out_dir, label, name):
    return os.path.join(out_dir, f"{label}__{name.replace('/', '-')}.csv.gz")


def frame(S, test, name, label, year, p):
    D = S.loc[test]
    return pd.DataFrame(dict(model=name, label=label, fold=year, panel=D.panel.values,
                             series=D.series.values, origin=D.origin.values, target=D.target.values,
                             h=D.h.values, state=D["state_" + label].values,
                             y=D["y_" + label].astype(int).values,
                             p=np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)))


def run(S, label, out_dir, makers: dict, years=C.TEST_YEARS, delay=0, log=log):
    """Fit every model on each fold and store its test predictions. Models that already have a
    file are skipped, so the function can be called again after an interruption."""
    os.makedirs(out_dir, exist_ok=True)
    ycol = "y_" + label
    for name, make in makers.items():
        f = _file(out_dir, label, name)
        if os.path.exists(f):
            continue
        t0, parts = time.time(), []
        for year in years:
            train, test = fold(S, year, ycol, delay)
            if len(test) == 0 or S.loc[train, ycol].sum() < 5:
                continue
            m = make().fit(S.loc[train], ycol)
            parts.append(frame(S, test, name, label, year, m.predict(S.loc[test])))
        pd.concat(parts, ignore_index=True).to_csv(f, index=False)
        log(f"  [{label}] {name}: {time.time() - t0:.0f}s")


def run_recurrent(S, label, out_dir, names=None, years=C.TEST_YEARS, log=log):
    """Recurrent networks; every fold is saved on its own, so a stopped run resumes inside a model."""
    from . import deep
    os.makedirs(os.path.join(out_dir, "folds"), exist_ok=True)
    ycol = "y_" + label
    tensors = {}
    for name in names or deep.MODELS:
        kind, anchor, tune = deep.MODELS[name]
        f = _file(out_dir, label, name)
        if os.path.exists(f):
            continue
        if anchor not in tensors:
            tensors[anchor] = deep.tensors(S, ycol, anchor)
        parts = []
        for year in years:
            ff = os.path.join(out_dir, "folds", f"{label}__{name}__{year}.csv.gz")
            if not os.path.exists(ff):
                train, test = fold(S, year, ycol)
                if len(test) == 0 or S.loc[train, ycol].sum() < 5:
                    continue
                t0 = time.time()
                p = deep.RecurrentModel(kind, anchor, tune).fit_predict(S, ycol, train, test, year, tensors[anchor])
                frame(S, test, name, label, year, p).to_csv(ff, index=False)
                log(f"  [{label}] {name} {year}: {time.time() - t0:.0f}s")
            parts.append(pd.read_csv(ff, parse_dates=["origin", "target"]))
        pd.concat(parts, ignore_index=True).to_csv(f, index=False)


def load(out_dir, label, names=None) -> pd.DataFrame:
    fs = sorted(f for f in os.listdir(out_dir) if f.startswith(label + "__") and f.endswith(".csv.gz"))
    P = [pd.read_csv(os.path.join(out_dir, f), parse_dates=["origin", "target"]) for f in fs]
    P = pd.concat(P, ignore_index=True)
    return P if names is None else P[P.model.isin(names)]


def common_rows(P: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Keep only the decisions that the reference model scored (identical rows for every model)."""
    ref = P.loc[P.model == reference, KEY].drop_duplicates()
    return P.merge(ref, on=KEY)


# ------------------------------------------------------------------ scores
def ece(y, p, bins=10):
    """Expected calibration error with ten equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def economic_value(y, p, ratios=np.linspace(0.02, 0.98, 49)) -> pd.DataFrame:
    """Relative economic value (Richardson, 2000) for users who act when p >= C/L (Eq. 5)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    s = y.mean()
    rows = []
    for r in ratios:
        act = p >= r
        hit = (act & (y == 1)).mean()
        false = (act & (y == 0)).mean()
        miss = (~act & (y == 1)).mean()
        e_fc = (hit + false) * r + miss
        e_rate = min(r, s)
        e_perfect = s * r
        rows.append(dict(cost_loss=r, value=(e_rate - e_fc) / (e_rate - e_perfect) if e_rate > e_perfect else np.nan))
    return pd.DataFrame(rows)


def score(g: pd.DataFrame) -> dict:
    y, p = g.y.values, g.p.values
    out = dict(n=len(y), shortfalls=int(y.sum()))
    if 0 < y.sum() < len(y):
        rate = y.mean()
        v = economic_value(y, p)
        k = (v.cost_loss >= 0.05) & (v.cost_loss <= 0.60)
        out.update(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                   bss=1 - brier_score_loss(y, p) / (rate * (1 - rate)), ece=ece(y, p),
                   value_mean=float(v.value[k].clip(lower=-1).mean()), value_max=float(v.value.max()))
    return out


def table(P: pd.DataFrame, by=()) -> pd.DataFrame:
    rows = []
    for k, g in P.groupby(["model", *by]):
        k = k if isinstance(k, tuple) else (k,)
        rows.append(dict(zip(["model", *by], k)) | score(g))
    return pd.DataFrame(rows)


def subsets(P: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC on all decisions, new shortfalls (destination normal at the decision month),
    continuing shortfalls and each horizon (Table 5 of the paper)."""
    parts = {"all": P, "new shortfalls": P[P.state == 0], "continuing shortfalls": P[P.state == 1]}
    for h in C.HORIZONS:
        parts[f"{h} month(s) ahead"] = P[P.h == h]
    rows = []
    for name, g in parts.items():
        for m, gm in g.groupby("model"):
            rows.append(dict(subset=name, model=m, pr_auc=average_precision_score(gm.y, gm.p)))
    return pd.DataFrame(rows).pivot(index="subset", columns="model", values="pr_auc")


# ------------------------------------------------------------------ tests
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def block_bootstrap(P: pd.DataFrame, a: str, b: str, n=1000, seed=0) -> dict:
    """Paired bootstrap of PR-AUC(a) - PR-AUC(b). Blocks are destination-years, because destinations
    share shocks within a year. Returns the mean gain, a 95 % interval and a one-sided p-value."""
    A = P[P.model == a].set_index(KEY).sort_index()
    B = P[P.model == b].set_index(KEY).sort_index()
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    blocks = (A.reset_index().series + "_" + A.reset_index().origin.dt.year.astype(str)).values
    names = np.unique(blocks)
    members = {k: np.where(blocks == k)[0] for k in names}
    rng = np.random.default_rng(seed)
    y, pa, pb = A.y.values, A.p.values, B.p.values
    gains = []
    for _ in range(n):
        ii = np.concatenate([members[k] for k in rng.choice(names, len(names), replace=True)])
        if 0 < y[ii].sum() < len(ii):
            gains.append(average_precision_score(y[ii], pa[ii]) - average_precision_score(y[ii], pb[ii]))
    gains = np.array(gains)
    return dict(gain=float(np.mean(gains)), lo=float(np.quantile(gains, 0.025)),
                hi=float(np.quantile(gains, 0.975)), p=float(np.mean(gains <= 0)))


def compare(P: pd.DataFrame, base: str, n=1000) -> pd.DataFrame:
    rows = [dict(versus=m) | block_bootstrap(P, base, m, n) for m in sorted(set(P.model) - {base})]
    T = pd.DataFrame(rows)
    T["p_holm"] = holm(T.p.values)
    return T


def alerts_equal_share(P: pd.DataFrame, base: str, thresholds=(C.WATCH, C.ACT)) -> pd.DataFrame:
    """Precision and share of shortfalls caught. RIPPLE uses its fixed thresholds; every other
    model gets the threshold that gives the same share of alarms (Table 7 of the paper)."""
    W = P.pivot_table(index=KEY, columns="model", values="p")
    y = P.drop_duplicates(KEY).set_index(KEY).y.reindex(W.index).values
    rows = []
    for t in thresholds:
        share = float((W[base] >= t).mean())
        for m in W.columns:
            cut = t if m == base else np.quantile(W[m], 1 - share)
            a = (W[m] >= cut).values
            rows.append(dict(level=t, alarm_share=share, model=m,
                             precision=(a & (y == 1)).sum() / max(a.sum(), 1),
                             caught=(a & (y == 1)).sum() / y.sum(),
                             false_alarm_rate=(a & (y == 0)).sum() / (y == 0).sum()))
    return pd.DataFrame(rows)
