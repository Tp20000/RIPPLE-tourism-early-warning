"""Integrity checks that any reader can rerun (Table A.1 of the paper).

    python tests/test_integrity.py

1. Eq. 3 holds exactly and the labels follow their definitions.
2. The normal level N_t is known twelve months ahead: cutting the data at month c does not change
   N for any month up to c + 12.
3. No look-ahead: features rebuilt from data cut at a decision month equal the stored features.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ripple import config as C, data, features as F, labels as L   # noqa: E402

CUTS = ["2016-06-01", "2018-12-01", "2019-08-01", "2023-06-01", "2024-12-01", "2025-09-01"]
FEATS = [c for c in F.ANCHORED if c != "h"] + ["K_thrA", "K_thrB"]


def check_identity(panels):
    for name, (lab, _) in panels.items():
        err = L.identity_error(lab)
        assert err < 1e-12, (name, err)
        d = lab.dropna(subset=["label_A"])
        assert ((d.y <= C.SHORTFALL_RATIO * d.y_ly).astype(float) == d.label_A).all()
        d = lab.dropna(subset=["label_B"])
        assert ((d.y <= C.SHORTFALL_RATIO * d.N).astype(float) == d.label_B).all()
        print(f"  {name}: identity error {err:.1e}, labels match their definitions")


def cut_data(d, cut):
    out = dict(d)
    for k in ("official", "air"):
        w = d[k].copy()
        w.loc[w.index > pd.Timestamp(cut)] = np.nan
        out[k] = w.dropna(how="all")
    return out


def check_normal_known_ahead(d, panels):
    for cut in CUTS:
        cp = L.build_panels(cut_data(d, cut), extend=12)
        for name in panels:
            full = panels[name][0].set_index(["series", "month"]).N
            part = cp[name][0]
            part = part[part.month <= pd.Timestamp(cut) + pd.DateOffset(months=12)].set_index(["series", "month"]).N
            both = part.dropna().index.intersection(full.dropna().index)
            diff = np.abs(full.loc[both] - part.loc[both]).max() / full.loc[both].max()
            assert diff < 1e-9, (cut, name, diff)
    print(f"  normal level identical when the data are cut at {len(CUTS)} dates")


def check_no_lookahead(d, panels, S):
    total = 0
    for cut in CUTS:
        cp = L.build_panels(cut_data(d, cut))
        Sc = F.all_rows(cp)
        Sc = Sc[Sc.s == pd.Timestamp(cut)].set_index(["series", "h"])[FEATS]
        Sf = S[S.s == pd.Timestamp(cut)].set_index(["series", "h"])[FEATS].loc[Sc.index]
        a, b = Sc.values.astype(float), Sf.values.astype(float)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b))
        assert same.all(), (cut, int((~same).sum()))
        total += same.size
    print(f"  {total} feature values rebuilt from cut data: 0 differences")


if __name__ == "__main__":
    d = data.load()
    panels = L.build_panels(d, extend=12)
    print("1. identity and labels")
    check_identity(panels)
    print("2. normal level known twelve months ahead")
    check_normal_known_ahead(d, panels)
    print("3. no look-ahead in the features")
    check_no_lookahead(d, L.build_panels(d), F.all_rows(L.build_panels(d)))
    print("ALL CHECKS PASSED")
