"""Unit tests for the evaluation and monitoring metrics."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from rollguard.metrics import Platt, ece, evaluate, ks_stat, psi, top_k_stats

rng = np.random.default_rng(0)


def test_psi_is_zero_for_identical_distributions():
    x = rng.normal(size=20_000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    ref = rng.normal(size=50_000)
    same = rng.normal(size=50_000)
    shifted = rng.normal(loc=1.0, size=50_000)
    assert psi(ref, same) < 0.01            # "stable" band
    assert psi(ref, shifted) > 0.25         # "significant shift" band


def test_psi_ignores_nans_and_handles_empty():
    ref = rng.normal(size=1000)
    with_nans = np.concatenate([ref, [np.nan] * 50])
    assert psi(ref, with_nans) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(psi(ref, np.array([np.nan])))


def test_ks_perfect_and_random():
    y = np.r_[np.zeros(500), np.ones(500)]
    assert ks_stat(y, y + 0.1) == pytest.approx(1.0)
    assert ks_stat(y, rng.random(1000)) < 0.15


def test_top_k_stats():
    y = np.array([0] * 90 + [1] * 10)
    p = np.arange(100) / 100            # the 10 bads have the highest scores
    recall, precision = top_k_stats(y, p, k=0.05)
    assert recall == pytest.approx(0.5) and precision == pytest.approx(1.0)


def test_ece_near_zero_when_calibrated():
    p = rng.random(100_000)
    y = (rng.random(100_000) < p).astype(int)
    assert ece(y, p) < 0.01
    assert ece(y, np.clip(p * 0.5, 0, 1)) > 0.2


def test_evaluate_matches_sklearn():
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    m = evaluate(y, p)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["gini"] == pytest.approx(2 * m["roc_auc"] - 1)
    assert 0 <= m["pr_auc"] <= 1


def test_platt_is_monotonic_and_calibrates():
    true_p = rng.random(50_000) * 0.1
    y = (rng.random(50_000) < true_p).astype(int)
    distorted = np.clip(true_p * 4, 1e-4, 0.99)        # over-predicts PD by ~4x
    cal = Platt().fit(distorted, y)
    out = cal(distorted)
    assert np.all(np.diff(out[np.argsort(distorted)]) >= -1e-12)
    assert abs(out.mean() - y.mean()) < 0.002
