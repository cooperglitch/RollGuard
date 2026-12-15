"""The out-of-time design: splits are ordered and separated by an embargo of >= horizon months."""
from __future__ import annotations

from rollguard.config import Config
from rollguard.features import add_months


FIT_SPLITS = ("train", "valid")     # models are trained / tuned / calibrated on these


def test_splits_are_time_ordered():
    starts = [a for a, _ in Config().splits.values()]
    assert starts == sorted(starts)
    assert all(a <= b for a, b in Config().splits.values())


def test_embargo_after_every_split_used_for_fitting():
    cfg = Config()
    for fit in FIT_SPLITS:
        fit_end = cfg.splits[fit][1]
        for name, (start, _) in cfg.splits.items():
            if start > fit_end:
                # The last label window of a fitting split must close before any later
                # split's first snapshot, or its outcomes overlap the evaluation period.
                assert add_months(fit_end, cfg.horizon) <= start, (fit, name)


def test_recalibration_window_is_observable_before_recovery():
    cfg = Config()
    recovery_start = cfg.splits["recovery"][0]
    assert add_months(cfg.recal_window[1], cfg.horizon) <= recovery_start


def test_add_months():
    assert add_months(201912, 1) == 202001
    assert add_months(202001, -1) == 201912
    assert add_months(201806, 6) == 201812
