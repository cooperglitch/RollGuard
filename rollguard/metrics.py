"""Credit-risk evaluation metrics: discrimination, calibration and stability."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, bins=10) -> float:
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    err = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            err += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return err / len(y)


def top_k_stats(y, p, k=0.05):
    """Recall and precision when the riskiest k share of accounts is flagged."""
    y, p = np.asarray(y), np.asarray(p)
    n = max(1, int(round(k * len(y))))
    top = np.argsort(-p)[:n]
    hits = y[top].sum()
    return hits / max(1, y.sum()), hits / n


def evaluate(y, p) -> dict:
    y = np.asarray(y)
    auc = roc_auc_score(y, p)
    rec5, prec5 = top_k_stats(y, p, 0.05)
    rec10, prec10 = top_k_stats(y, p, 0.10)
    return {
        "n": int(len(y)), "bad_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(auc),
        "gini": float(2 * auc - 1), "ks": ks_stat(y, p),
        "recall@5%": float(rec5), "precision@5%": float(prec5),
        "lift@10%": float(prec10 / max(y.mean(), EPS)),
        "brier": float(brier_score_loss(y, p)), "ece": float(ece(y, p)),
        "mean_pd": float(np.mean(p)),
    }


def confusion_at_top(y, p, k=0.05):
    n = max(1, int(round(k * len(y))))
    thr = np.sort(p)[::-1][n - 1]
    return confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]), float(thr)


def psi(expected, actual, bins=10) -> float:
    """Population Stability Index with bins set on the expected (reference) distribution."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    ei = np.bincount(np.searchsorted(edges, e, side="right"), minlength=len(edges) + 1) / len(e)
    ai = np.bincount(np.searchsorted(edges, a, side="right"), minlength=len(edges) + 1) / len(a)
    ei, ai = np.clip(ei, 1e-4, None), np.clip(ai, 1e-4, None)
    return float(np.sum((ai - ei) * np.log(ai / ei)))


class Platt:
    """Logistic recalibration on the log-odds of a score."""

    def fit(self, p, y, w=None):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)
        self.lr.fit(logit(p).reshape(-1, 1), y, sample_weight=w)
        return self

    def __call__(self, p):
        return self.lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]
