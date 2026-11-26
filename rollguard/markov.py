"""Markov roll-rate baseline: the classic delinquency-transition model used by lenders.

Monthly transition matrices are estimated per FICO band on the training window; the
probability of reaching 90+ DPD within H months is read from the H-step matrix with
states 3 (90+/loss) and 4 (paid off) treated as absorbing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import text

from .features import render_sql

STATE_NAMES = ["Current", "30 DPD", "60 DPD", "90+ / loss", "Paid off"]


def fico_segment(fico: pd.Series) -> np.ndarray:
    f = fico.to_numpy(dtype=float)
    return np.select([np.isnan(f), f < 660, f < 720], ["unknown", "fico<660", "fico 660-719"],
                     default="fico 720+")


class MarkovRollRate:
    def __init__(self, horizon: int, alpha: float = 1.0):
        self.horizon = horizon
        self.alpha = alpha        # Laplace smoothing
        self.P: dict[str, np.ndarray] = {}
        self.PH: dict[str, np.ndarray] = {}
        self.counts: pd.DataFrame | None = None

    def fit(self, engine, start: int, end: int) -> "MarkovRollRate":
        sql = render_sql("roll_rates.sql", start=int(start), end=int(end))
        c = pd.read_sql(text(sql), engine)
        self.counts = c
        segs = list(c["seg"].unique()) + ["_all"]
        for seg in segs:
            sub = c if seg == "_all" else c[c["seg"] == seg]
            M = np.zeros((5, 5))
            for s, s2, n in sub[["s", "s_next", "n"]].itertuples(index=False):
                M[int(s), int(s2)] += n
            M[:3] += self.alpha
            M[3, 3] = M[4, 4] = 1.0          # absorbing states
            P = M / M.sum(axis=1, keepdims=True)
            self.P[seg] = P
            self.PH[seg] = np.linalg.matrix_power(P, self.horizon)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        seg = fico_segment(df["fico"])
        state = np.clip(df["dlq_now"].to_numpy(dtype=int), 0, 2)
        out = np.empty(len(df))
        for s in np.unique(seg):
            m = seg == s
            PH = self.PH.get(s, self.PH["_all"])
            out[m] = PH[state[m], 3]
        return out
