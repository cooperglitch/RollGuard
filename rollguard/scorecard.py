"""Weight-of-Evidence logistic scorecard: the industry-standard, regulator-friendly baseline.

WoE convention here: woe = ln(%bad / %good), so a positive WoE means riskier and the
logistic coefficients come out positive. Scorecard points follow the usual
"points to double the odds" (PDO) scaling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class WoEScorecard:
    def __init__(self, num_cols, cat_cols, n_bins=10, min_iv=0.02, C=1.0,
                 pdo=20.0, base_score=600.0, base_odds=50.0):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.n_bins, self.min_iv, self.C = n_bins, min_iv, C
        self.pdo, self.base_score, self.base_odds = pdo, base_score, base_odds
        self.edges: dict = {}
        self.woe: dict = {}
        self.iv: pd.Series | None = None
        self.selected: list[str] = []
        self.lr: LogisticRegression | None = None

    # ------------------------------------------------------------- binning
    def _bin(self, col: str, x: pd.Series) -> np.ndarray:
        if col in self.cat_cols:
            return x.astype(str).to_numpy()
        v = x.to_numpy(dtype=float)
        b = np.searchsorted(self.edges[col], v, side="right").astype(object)
        b[np.isnan(v)] = "missing"
        return b

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None):
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        y = np.asarray(y, dtype=float)
        B, G = (w * y).sum(), (w * (1 - y)).sum()
        ivs = {}
        for col in self.num_cols + self.cat_cols:
            if col in self.num_cols:
                v = X[col].to_numpy(dtype=float)
                uniq = np.unique(v[np.isfinite(v)])
                if len(uniq) <= 2 * self.n_bins:
                    # low-cardinality (counts, flags, DPD buckets): one bin per value, so
                    # e.g. 0 / 30 / 60 DPD are never merged by quantile ties
                    self.edges[col] = uniq[1:]
                else:
                    qs = np.nanquantile(v, np.linspace(0, 1, self.n_bins + 1)[1:-1])
                    self.edges[col] = np.unique(qs)
            bins = self._bin(col, X[col])
            t = pd.DataFrame({"b": bins, "bad": w * y, "good": w * (1 - y)}) \
                .groupby("b", sort=False).sum()
            pb = (t["bad"] + 0.5) / (B + 0.5 * len(t))
            pg = (t["good"] + 0.5) / (G + 0.5 * len(t))
            woe = np.log(pb / pg)
            self.woe[col] = woe.to_dict()
            ivs[col] = float(((pb - pg) * woe).sum())
        self.iv = pd.Series(ivs).sort_values(ascending=False)
        self.selected = [c for c in self.iv.index if self.iv[c] >= self.min_iv]
        Z = self.transform(X)
        self.lr = LogisticRegression(C=self.C, max_iter=2000)
        self.lr.fit(Z, y, sample_weight=w)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in self.selected:
            m = self.woe[col]
            cols.append(np.array([m.get(b, 0.0) for b in self._bin(col, X[col])], dtype=float))
        return np.column_stack(cols)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self.transform(X))[:, 1]

    # ------------------------------------------------------------- points
    def points_table(self) -> pd.DataFrame:
        """Scorecard points per (feature, bin). Higher score = lower risk."""
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        n = len(self.selected)
        rows = []
        for coef, col in zip(self.lr.coef_[0], self.selected):
            for b, woe in self.woe[col].items():
                label = b
                if col in self.num_cols and b != "missing":
                    e = self.edges[col]
                    lo = "-inf" if b == 0 else f"{e[b - 1]:.4g}"
                    hi = "inf" if b == len(e) else f"{e[b]:.4g}"
                    label = f"[{lo}, {hi})"
                pts = offset / n - factor * (coef * woe + self.lr.intercept_[0] / n)
                rows.append({"feature": col, "bin": label, "woe": woe, "points": round(pts, 1)})
        return pd.DataFrame(rows)
