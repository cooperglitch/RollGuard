"""GRU over the last 12 months of payment behaviour + MLP over static attributes."""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

log = logging.getLogger(__name__)

STATIC_ONEHOT = ["occupancy", "channel", "prop_type", "purpose"]


class StaticPrep:
    """Median-impute + standardise numerics, one-hot a few low-cardinality categoricals."""

    def __init__(self, num_cols):
        self.num_cols = list(num_cols)

    def fit(self, df: pd.DataFrame):
        x = df[self.num_cols].astype("float32")
        self.med = x.median()
        x = x.fillna(self.med)
        self.mu, self.sd = x.mean(), x.std().replace(0, 1).fillna(1)
        self.levels = {c: list(df[c].astype(str).value_counts().index[:8]) for c in STATIC_ONEHOT}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.num_cols].astype("float32")
        miss = x.isna().to_numpy(dtype=np.float32)
        x = ((x.fillna(self.med) - self.mu) / self.sd).clip(-6, 6).to_numpy(dtype=np.float32)
        oh = [(df[c].astype(str).to_numpy()[:, None] == np.array(lv)[None, :]).astype(np.float32)
              for c, lv in self.levels.items()]
        return np.hstack([x, miss] + oh).astype(np.float32)


class SeqNet(nn.Module):
    def __init__(self, seq_dim: int, static_dim: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden, batch_first=True)
        self.static = nn.Sequential(nn.Linear(static_dim, 64), nn.ReLU(), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(hidden + 64, 64), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(64, 1))

    def forward(self, seq, stat):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], self.static(stat)], dim=1)).squeeze(1)


def _predict(model, seq, stat, batch=8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), batch):
            out.append(torch.sigmoid(model(torch.from_numpy(seq[i:i + batch]),
                                           torch.from_numpy(stat[i:i + batch]))).numpy())
    return np.concatenate(out)


def train_gru(seq_tr, st_tr, y_tr, w_tr, seq_va, st_va, y_va, *, hidden, epochs, batch, seed,
              patience=2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    model = SeqNet(seq_tr.shape[2], st_tr.shape[1], hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos = float((w_tr * y_tr).sum())
    neg = float((w_tr * (1 - y_tr)).sum())
    pos_weight = torch.tensor(min(20.0, np.sqrt(neg / max(pos, 1.0))))
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    w_norm = (w_tr / w_tr.mean()).astype(np.float32)

    best, best_state, bad_epochs = -1.0, None, 0
    n = len(y_tr)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            logits = model(torch.from_numpy(seq_tr[b]), torch.from_numpy(st_tr[b]))
            loss = (loss_fn(logits, torch.from_numpy(y_tr[b].astype(np.float32)))
                    * torch.from_numpy(w_norm[b])).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        ap = average_precision_score(y_va, _predict(model, seq_va, st_va))
        log.info("GRU epoch %d  train loss %.4f  valid PR-AUC %.4f", ep + 1, tot / n, ap)
        if ap > best:
            best, bad_epochs = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model


predict_gru = _predict
