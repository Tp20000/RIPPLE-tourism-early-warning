"""Recurrent comparison models, including our rebuild of the hierarchical attention LSTM of
Verma et al. (2026, Annals of Tourism Research Empirical Insights 7, 100220).

The original code is not public. The rebuild follows the published description: a short-term LSTM
and a stacked long-term LSTM with a residual connection, feature-level and temporal attention, and a
cascade that feeds the predicted risk of each horizon into the next. Hotel review sentiment is not
available for these destinations, so the networks see the same arrival signals as the other models.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SEQ_LEN = 24
ANCHOR_COLS = ["B_persist_yoy", "B_persist_yoy_mean3", "B_gap_tau12", "B_yoy_tau12"]
# hidden size / learning rate grid for the tuned version (the ranges reported by Verma et al.)
GRID = [(16, 1e-3), (32, 1e-3), (64, 1e-3), (16, 1e-2), (32, 1e-2), (64, 1e-2)]


def tensors(S: pd.DataFrame, ycol: str, anchor: bool) -> dict:
    """Sequences of the last 24 months of [yoy change, gap, shortfall flag, observed, month sin/cos]
    for every (series, decision month); per-horizon inputs: target month, horizon and, when
    anchor=True, the anchored base-effect features."""
    S0 = S[S.h == 1].sort_values(["series", "s"])
    keys, seqs = [], []
    for name, g in S0.groupby("series", sort=False):
        v = g[["D_yoy0", "D_gap0", "D_short_now"]].astype(float).values
        seen = ~np.isnan(v[:, 0])
        v = np.clip(np.nan_to_num(v), -3, 3)
        mo = pd.DatetimeIndex(g.s).month.values
        f = np.c_[v, seen, np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)].astype(np.float32)
        f = np.r_[np.zeros((SEQ_LEN - 1, f.shape[1]), np.float32), f]
        for i, s in enumerate(g.s.values):
            keys.append((name, pd.Timestamp(s)))
            seqs.append(f[i:i + SEQ_LEN])
    pos = {k: i for i, k in enumerate(keys)}
    acols = ANCHOR_COLS if anchor else []
    width = 2 + 3 + 2 * len(acols)
    st = np.zeros((len(keys), 3, width), np.float32)
    y = np.zeros((len(keys), 3), np.float32)
    has = np.zeros((len(keys), 3), bool)
    row = np.full((len(keys), 3), -1)
    ii = np.array([pos[(a, pd.Timestamp(b))] for a, b in zip(S.series.values, S.s.values)])
    hh = S.h.values.astype(int) - 1
    st[ii, hh, 0] = S.M_month_sin.values
    st[ii, hh, 1] = S.M_month_cos.values
    st[ii, hh, 2 + hh] = 1
    for j, c in enumerate(acols):
        v = S[c].astype(float).values
        st[ii, hh, 5 + 2 * j] = np.clip(np.nan_to_num(v), -3, 3)
        st[ii, hh, 6 + 2 * j] = ~np.isnan(v)
    yy = S[ycol].values
    y[ii, hh] = np.nan_to_num(yy)
    has[ii, hh] = ~np.isnan(yy)
    row[ii, hh] = S.index.values
    return dict(seq=np.stack(seqs), st=st, y=y, has=has, row=row)


def _networks():
    import torch
    from torch import nn

    class Recurrent(nn.Module):
        def __init__(self, f, s, kind="lstm", hid=32):
            super().__init__()
            self.rnn = (nn.GRU if kind == "gru" else nn.LSTM)(f, hid, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hid + s, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, seq, st):
            o, _ = self.rnn(seq)
            z = o[:, -1]
            return torch.stack([self.head(torch.cat([z, st[:, h]], 1)).squeeze(1) for h in range(3)], 1)

    class HierarchicalAttentionLSTM(nn.Module):
        def __init__(self, f, s, hid=32, short=6):
            super().__init__()
            self.short = short
            self.feat_att = nn.Sequential(nn.Linear(f, f), nn.Tanh(), nn.Linear(f, f))
            self.lstm_short = nn.LSTM(f, hid, batch_first=True)
            self.lstm_long1 = nn.LSTM(f, hid, batch_first=True)
            self.lstm_long2 = nn.LSTM(hid, hid, batch_first=True)
            self.temp_att = nn.Linear(hid, 1)
            self.fuse = nn.Sequential(nn.Linear(3 * hid, hid), nn.Tanh())
            self.head = nn.Sequential(nn.Linear(hid + s + 1, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, seq, st):
            x = seq * torch.softmax(self.feat_att(seq), -1) * seq.shape[-1]   # feature attention
            hs, _ = self.lstm_short(x[:, -self.short:])
            h1, _ = self.lstm_long1(x)
            h2, _ = self.lstm_long2(h1)
            h2 = h2 + h1                                                     # residual connection
            w = torch.softmax(self.temp_att(h2).squeeze(-1), 1)             # temporal attention
            ctx = (w.unsqueeze(-1) * h2).sum(1)
            risk = self.fuse(torch.cat([hs[:, -1], h2[:, -1], ctx], 1))
            prev, out = torch.zeros(seq.shape[0], 1), []
            for h in range(3):                                               # cascade over horizons
                z = self.head(torch.cat([risk, st[:, h], prev], 1)).squeeze(1)
                out.append(z)
                prev = torch.sigmoid(z).unsqueeze(1)
            return torch.stack(out, 1)

    return Recurrent, HierarchicalAttentionLSTM


def _train(kind, hid, lr, T, train_mask, val_mask, seeds, epochs=60, patience=8):
    import torch
    from torch import nn
    Recurrent, HALSTM = _networks()
    torch.set_num_threads(int(os.environ.get("RIPPLE_TORCH_THREADS", "1")))
    seq, st, y = torch.tensor(T["seq"]), torch.tensor(T["st"]), torch.tensor(T["y"])
    mtr = torch.tensor(train_mask.astype(np.float32))
    mva = torch.tensor(val_mask.astype(np.float32))
    itr = np.where(train_mask.any(1))[0]
    iva = np.where(val_mask.any(1))[0]
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    nets, vals = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        net = HALSTM(seq.shape[-1], st.shape[-1], hid) if kind == "halstm" else \
            Recurrent(seq.shape[-1], st.shape[-1], kind, hid)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        best, state, bad = 1e9, None, 0
        for _ in range(epochs):
            net.train()
            order = np.random.permutation(itr)
            for b in range(0, len(order), 64):
                j = order[b:b + 64]
                opt.zero_grad()
                loss = (lossf(net(seq[j], st[j]), y[j]) * mtr[j]).sum() / mtr[j].sum().clamp(min=1)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float((lossf(net(seq[iva], st[iva]), y[iva]) * mva[iva]).sum()
                           / mva[iva].sum().clamp(min=1)) if len(iva) else float(loss)
            if vl < best - 1e-4:
                best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(state)
        nets.append(net.eval())
        vals.append(best)
    return nets, float(np.mean(vals))


class RecurrentModel:
    """kind: 'lstm', 'gru' or 'halstm' (hierarchical attention LSTM). tune=True picks the hidden size
    and learning rate on the last training year, then refits three seeds."""

    def __init__(self, kind, anchor=False, tune=False, seeds=(0, 1, 2)):
        self.kind, self.anchor, self.tune, self.seeds = kind, anchor, tune, seeds

    def fit_predict(self, S, ycol, train, test, year, T):
        import torch
        tr = np.zeros(len(S) + 1, bool)
        tr[np.asarray(train)] = True
        te = np.zeros(len(S) + 1, bool)
        te[np.asarray(test)] = True
        mask = tr[T["row"]] & T["has"]
        tyear = np.r_[S.target.dt.year.values, 0][T["row"]]
        val = mask & (tyear == year - 1)
        fit = mask & ~val
        if val.sum() < 30 or T["y"][val].sum() < 3:
            fit, val = mask, mask
        hid, lr = 32, 1e-3
        if self.tune:
            scores = [(_train(self.kind, h, l, T, fit, val, (0,))[1], h, l) for h, l in GRID]
            _, hid, lr = min(scores)
        nets, _ = _train(self.kind, hid, lr, T, fit, val, self.seeds)
        with torch.no_grad():
            P = np.mean([torch.sigmoid(n(torch.tensor(T["seq"]), torch.tensor(T["st"]))).numpy()
                         for n in nets], 0)
        keep = te[T["row"]] & T["has"]
        return pd.Series(P[keep], index=T["row"][keep]).reindex(test).values


MODELS = {
    "Hierarchical attention LSTM (Verma et al., 2026)": ("halstm", False, False),
    "Hierarchical attention LSTM, tuned, anchored features": ("halstm", True, True),
    "LSTM": ("lstm", False, False),
    "GRU": ("gru", False, False),
}
