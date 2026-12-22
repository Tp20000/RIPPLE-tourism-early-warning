"""Run the RIPPLE pipeline step by step. Every step stores its output and is skipped when the
output exists, so the script can be started again after an interruption (for example when a
Colab session ends).

    python run.py                       # all CPU steps
    python run.py --steps labels,ripple # selected steps
    python run.py --out /content/drive/MyDrive/RIPPLE/run   # keep everything on Google Drive

Steps
  labels      normal level, labels A and B, identity check, forecast rows      (seconds)
  benchmarks  simple, statistical and machine-learning comparison models       (about 2 min)
  ripple      ETS forecasts and RIPPLE's members, pooled                       (about 3 min)
  recurrent   LSTM, GRU and the hierarchical attention LSTM rebuild            (about 15 min on CPU)
  chronos     Chronos-2 forecasts (GPU recommended; optional, see README)
  evaluate    tables of the paper from the stored predictions                  (about 5 min)
  figures     figures of the paper                                             (seconds)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from ripple import config as C
from ripple import data, decision, evaluate as E, features as F, figures as G, labels as L, models as M

ALL = ["labels", "benchmarks", "ripple", "recurrent", "evaluate", "figures"]
REF = "results/predictions"      # predictions used in the paper (shipped with the code)
LSTM = "Hierarchical attention LSTM (Verma et al., 2026)"
MEMBER = "Chronos-2 given the normal level (RIPPLE member)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--steps", default=",".join(ALL))
    ap.add_argument("--chronos_form", default="anchored", choices=["anchored", "plain", "cross"])
    a = ap.parse_args()
    steps = a.steps.split(",")
    out, preds, cache = a.out, f"{a.out}/predictions", f"{a.out}/cache"
    for d in (out, preds, cache, f"{out}/tables", f"{out}/figures"):
        os.makedirs(d, exist_ok=True)

    d = data.load()
    panels = L.build_panels(d)
    rows_file = f"{cache}/rows.pkl"
    if not os.path.exists(rows_file):
        F.all_rows(panels).to_pickle(rows_file)
    S = pd.read_pickle(rows_file)
    test_rows = S[S.origin.dt.year.isin(C.TEST_YEARS) & (S.y_A.notna() | S.y_B.notna())]

    if "labels" in steps:
        for name, (lab, _) in panels.items():
            lab.to_csv(f"{out}/tables/labels_{name}.csv", index=False)
            E.log(f"{name}: {lab.series.nunique()} series, identity error {L.identity_error(lab):.1e}")
        E.log(f"forecast rows: {len(S)}; labelled A {int(S.y_A.notna().sum())}, B {int(S.y_B.notna().sum())}")

    ets = None
    if {"benchmarks", "ripple"} & set(steps):
        E.log("ETS forecasts (cached)")
        ets = M.ets_forecasts(panels, test_rows, f"{cache}/ets.pkl", log=E.log)

    if "benchmarks" in steps:
        for lb in "AB":
            E.run(S, lb, preds, M.benchmarks(ets))

    if "chronos" in steps:
        from ripple.foundation import chronos_forecasts
        chronos_forecasts(panels, test_rows, f"{cache}/chronos2_{a.chronos_form}.pkl", form=a.chronos_form, log=E.log)

    if "ripple" in steps:
        ch_file = f"{cache}/chronos2_anchored.pkl"
        if os.path.exists(ch_file):
            ch = pd.read_pickle(ch_file)
            for lb in "AB":
                E.run(S, lb, preds, {"RIPPLE": lambda: M.RIPPLE(ets, ch)})
        else:
            # Without a GPU: refit the four CPU members and pool them with the stored Chronos-2 member.
            for lb in "AB":
                members = {"Logistic regression (anchored)": lambda: M.Classifier(M.make_logistic),
                           "Random forest (anchored)": lambda: M.Classifier(M.make_forest),
                           "LightGBM (anchored)": lambda: M.Classifier(M.make_lightgbm),
                           "ETS": lambda: M.ForecastMember(ets, "normal")}
                E.run(S, lb, preds, members)
                P = pd.concat([E.load(preds, lb, list(members)), E.load(REF, lb, [MEMBER])])
                W = P.pivot_table(index=E.KEY, columns="model", values="p").dropna()
                meta = P.drop_duplicates(E.KEY).set_index(E.KEY).loc[W.index]
                R = meta.reset_index()[["label", "fold", "panel", "series", "origin", "target", "h", "state", "y"]]
                R.insert(0, "model", "RIPPLE (refit)")
                R["p"] = M.pool([W[c].values for c in W.columns])
                R.to_csv(E._file(preds, lb, "RIPPLE (refit)"), index=False)
                ref = E.load(REF, lb, ["RIPPLE"]).set_index(E.KEY).p
                diff = np.abs(R.set_index(E.KEY).p - ref.reindex(R.set_index(E.KEY).index)).max()
                E.log(f"[{lb}] RIPPLE refit: PR-AUC {E.score(R)['pr_auc']:.3f} "
                      f"(paper {E.score(E.load(REF, lb, ['RIPPLE']))['pr_auc']:.3f}); largest difference {diff:.3f}")

    if "recurrent" in steps:
        for lb in "AB":
            E.run_recurrent(S, lb, preds)

    if "evaluate" in steps:
        summary = {}
        for lb in "AB":
            P = E.load(REF, lb)
            P = E.common_rows(P, "RIPPLE")
            T = E.table(P).sort_values("pr_auc", ascending=False)
            T.to_csv(f"{out}/tables/scores_label{lb}.csv", index=False)
            E.compare(P, "RIPPLE").to_csv(f"{out}/tables/gains_label{lb}.csv", index=False)
            E.subsets(P).to_csv(f"{out}/tables/subsets_label{lb}.csv")
            E.alerts_equal_share(P, "RIPPLE").to_csv(f"{out}/tables/alerts_label{lb}.csv", index=False)
            summary[lb] = T.set_index("model").pr_auc.round(3).to_dict()
            E.log(f"label {lb}:\n" + T[["model", "pr_auc", "roc_auc", "bss", "ece", "value_mean"]].round(3).to_string(index=False))
        eps = pd.concat([L.episodes(lab).assign(panel=name) for name, (lab, _) in panels.items()])
        eps.to_csv(f"{out}/tables/episodes.csv", index=False)
        decision.kaplan_meier(eps, "panel").to_csv(f"{out}/tables/recovery_norms.csv", index=False)
        json.dump(summary, open(f"{out}/tables/summary.json", "w"), indent=1)

    if "figures" in steps:
        P = {lb: E.common_rows(E.load(REF, lb), "RIPPLE") for lb in "AB"}
        G.base_effects(panels["air"][0], "AIR Prayagraj", "2023-07-01", "2026-07-01", f"{out}/figures/Figure_2.pdf")
        G.by_year(P, ["RIPPLE", LSTM, "Seasonal naive"], f"{out}/figures/Figure_3.pdf")
        counts = G.by_destination(P, LSTM, f"{out}/figures/Figure_4.pdf")
        G.cases(P["A"], panels, [
            ("Kashmir Domestic", "Kashmir, domestic visitors (official): unrest from July 2016", "2016-01-01", "2017-07-01", "2016-07-08"),
            ("AIR Kashmir (Srinagar)", "Srinagar air arrivals: Pahalgam attack, April 2025", "2024-10-01", "2026-07-01", "2025-04-22"),
            ("AIR Himachal (Kullu, Dharamsala, Shimla)", "Himachal air arrivals: airport closures in May 2025 and monsoon floods",
             "2024-10-01", "2026-07-01", "2025-05-07"),
        ], LSTM, f"{out}/figures/Figure_5.pdf")
        E.log(f"figures written; RIPPLE higher than the LSTM at {counts}")


if __name__ == "__main__":
    main()
