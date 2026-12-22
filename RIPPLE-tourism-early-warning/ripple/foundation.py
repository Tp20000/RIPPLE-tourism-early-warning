"""Chronos-2 forecasts for RIPPLE's second local member (needs a GPU for a reasonable run time).

Chronos-2 (Ansari et al., 2025) is used zero-shot. RIPPLE gives it the normal level N as a covariate
for the past and the next nine months; this is allowed because N at month t+j uses data up to
t+j-12 only. Forecasts are cached per (series, decision month) and saved after every batch.

The plain and cross-learning forms reported in the paper are the same call without the covariate,
and with cross_learning=True on all destinations of one decision month.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

LEVELS = [0.01, 0.05] + [round(0.10 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]   # 21 quantiles


def _context(y: pd.Series, s, maxlen=240, minlen=36):
    v = y.loc[:s].iloc[-maxlen:]
    ok = v.notna().values
    if ok.sum() < minlen or not ok[-1]:
        return None
    return v.iloc[int(np.argmax(ok)):]


def _with_normal(ctx: pd.Series, N: pd.Series, s, max_lead):
    past = N.reindex(ctx.index)
    past = past.where(past.notna(), ctx).interpolate(limit_area="inside").ffill().bfill()
    future = N.reindex(pd.date_range(pd.Timestamp(s) + pd.DateOffset(months=1), periods=max_lead, freq="MS"))
    if future.isna().any() or past.isna().any():
        return None
    return {"target": ctx.values.astype(np.float32),
            "past_covariates": {"normal": past.values.astype(np.float32)},
            "future_covariates": {"normal": future.values.astype(np.float32)}}


def chronos_forecasts(panels: dict, rows: pd.DataFrame, cache_file: str, form="anchored",
                      model_id="amazon/chronos-2", max_lead=9, batch=128, log=print) -> dict:
    """form: 'anchored' (RIPPLE's member), 'plain' or 'cross' (cross-learning)."""
    import torch
    from chronos import Chronos2Pipeline
    cache = pd.read_pickle(cache_file) if os.path.exists(cache_file) else {}
    ys = {n: lab.pivot(index="month", columns="series", values="y").astype(float).asfreq("MS")
          for n, (lab, _) in panels.items()}
    ns = {n: lab.pivot(index="month", columns="series", values="N").astype(float).asfreq("MS")
          for n, (lab, _) in panels.items()}
    need = rows[["panel", "series", "s"]].drop_duplicates()
    need = need.assign(s=pd.to_datetime(need.s)).sort_values(["s", "panel", "series"])
    todo = [r for r in need.itertuples(index=False) if (r.series, r.s) not in cache]
    if not todo:
        return cache
    pipe = Chronos2Pipeline.from_pretrained(model_id, device_map="cuda" if torch.cuda.is_available() else "cpu")
    if form == "cross":       # one joint forecast per decision month, so no later data can mix in
        groups = [list(g.itertuples(index=False)) for _, g in pd.DataFrame(todo).groupby("s")]
    else:
        groups = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    for gi, grp in enumerate(groups):
        items, inputs = [], []
        for r in grp:
            ctx = _context(ys[r.panel][r.series], r.s)
            if ctx is None:
                cache[(r.series, r.s)] = None
                continue
            x = _with_normal(ctx, ns[r.panel][r.series], r.s, max_lead) if form == "anchored" else None
            inputs.append(x if x is not None else {"target": ctx.values.astype(np.float32)})
            items.append(r)
        if not inputs:
            continue
        kw = dict(prediction_length=max_lead, quantile_levels=LEVELS)
        if form == "cross":
            kw.update(cross_learning=True, batch_size=len(inputs))
        out = [None] * len(inputs)
        # inputs with and without covariates go in separate calls (one schema per call)
        for idx in ([i for i, x in enumerate(inputs) if "past_covariates" in x],
                    [i for i, x in enumerate(inputs) if "past_covariates" not in x]):
            if idx:
                q, _ = pipe.predict_quantiles([inputs[i] for i in idx], **kw)
                for i, qq in zip(idx, q):
                    out[i] = qq
        for r, qq in zip(items, out):
            q = qq.detach().float().cpu().numpy()
            q = q.reshape(q.shape[-2], q.shape[-1])
            q = np.maximum.accumulate(np.maximum(q, 1.0), axis=1)
            cache[(r.series, r.s)] = (np.array(LEVELS), np.log(q))
        pd.to_pickle(cache, cache_file)
        log(f"  Chronos-2 ({form}) batch {gi + 1}/{len(groups)}")
    return cache
