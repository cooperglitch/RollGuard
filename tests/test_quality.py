"""Data-quality checks must pass on clean data and catch the problems that corrupt windows."""
from __future__ import annotations

import pytest
from sqlalchemy import text

from rollguard.ingest import get_engine
from rollguard.quality import DataQualityError, check_data, run_checks


def _exec(cfg, sql: str) -> None:
    engine = get_engine(cfg)
    with engine.begin() as con:
        con.execute(text(sql))
    engine.dispose()


def _checks(cfg) -> dict:
    engine = get_engine(cfg)
    try:
        return run_checks(engine)
    finally:
        engine.dispose()


def test_clean_synthetic_data_passes(cfg):
    res = check_data(cfg)
    assert res["duplicate_rows"] == 0
    assert res["orphan_perf_rows"] == 0
    assert res["missing_calendar_months"] == []
    assert (cfg.report_dir / "data_quality.md").exists()


def test_duplicate_rows_are_a_hard_error(cfg):
    _exec(cfg, "INSERT INTO perf SELECT * FROM perf WHERE rowid IN "
               "(SELECT MIN(rowid) FROM perf GROUP BY loan_key LIMIT 3)")
    assert _checks(cfg)["duplicate_rows"] == 3
    with pytest.raises(DataQualityError, match="duplicate"):
        check_data(cfg)
    # ...unless the caller asks only for a report.
    assert check_data(cfg, raise_on_error=False)["duplicate_rows"] == 3


def test_orphan_rows_are_a_hard_error(cfg):
    _exec(cfg, "DELETE FROM orig WHERE loan_key = (SELECT MIN(loan_key) FROM perf)")
    assert _checks(cfg)["orphan_perf_rows"] > 0
    with pytest.raises(DataQualityError, match="origination"):
        check_data(cfg)


def test_loan_level_gap_is_reported(cfg):
    base = _checks(cfg)["gap_months_total"]
    # Remove one month from the middle of the longest-lived loan's history.
    _exec(cfg, """
        DELETE FROM perf WHERE rowid = (
            SELECT rowid FROM perf
            WHERE loan_key = (SELECT loan_key FROM perf GROUP BY loan_key
                              ORDER BY COUNT(*) DESC LIMIT 1)
            ORDER BY period LIMIT 1 OFFSET 10)""")
    res = _checks(cfg)
    assert res["gap_months_total"] == base + 1
    assert res["loans_with_gaps"] >= 1


def test_missing_calendar_month_is_reported(cfg):
    _exec(cfg, "DELETE FROM perf WHERE period = 201805")
    assert 201805 in _checks(cfg)["missing_calendar_months"]


def test_partial_month_load_is_reported(cfg):
    _exec(cfg, "DELETE FROM perf WHERE period = 201706 AND loan_key % 4 <> 0")
    assert 201706 in _checks(cfg)["low_row_months"]
