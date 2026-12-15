"""Data-quality checks on the loaded tables, run between ingest and feature building.

The snapshot SQL uses ROWS-based window frames ("11 PRECEDING", "1 FOLLOWING AND 6 FOLLOWING"),
which assume one row per loan per month. A duplicate (loan, month) row or a missing month silently
stretches or shrinks those windows, so a 6-row label window can cover more than 6 calendar months.
These checks catch that before any feature is built.

Hard errors (raise): duplicate (loan_key, period) rows, performance rows with no origination
record. Warnings (reported): per-loan reporting gaps, calendar months with no data or an abnormal
row count, high missing-value rates after sentinel masking.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from .config import Config
from .ingest import get_engine

log = logging.getLogger(__name__)

# A calendar month whose row count drops below this share of the median of the 3 months
# is flagged as a likely partial load.
ROW_DROP_RATIO = 0.5
# Origination fields where Freddie Mac sentinels (9999 / 999) were masked to NULL at ingest.
MISSING_FIELDS = ["fico", "orig_dti", "orig_ltv", "orig_cltv"]
MISSING_WARN = 0.05


class DataQualityError(ValueError):
    """Raised when the loaded data would corrupt point-in-time features."""


def _month_index(yyyymm: pd.Series) -> pd.Series:
    return (yyyymm // 100) * 12 + yyyymm % 100 - 1


def run_checks(engine) -> dict:
    """Run every check and return the findings as a dict (no side effects)."""
    with engine.connect() as con:
        q = lambda sql: pd.read_sql(text(sql), con)  # noqa: E731

        dupes = q("""
            SELECT loan_key, period, COUNT(*) AS n FROM perf
            GROUP BY loan_key, period HAVING COUNT(*) > 1
        """)
        orphans = int(con.execute(text("""
            SELECT COUNT(*) FROM perf p
            LEFT JOIN orig o ON o.loan_key = p.loan_key
            WHERE o.loan_key IS NULL
        """)).scalar())
        # Gaps inside a loan's history: expected months (first..last) vs rows present.
        gaps = q("""
            SELECT loan_key, COUNT(*) AS n_rows, MIN(mi) AS first_mi, MAX(mi) AS last_mi
            FROM perf GROUP BY loan_key
        """)
        per_month = q("SELECT period, COUNT(*) AS n_rows FROM perf GROUP BY period ORDER BY period")
        n_loans = int(con.execute(text("SELECT COUNT(*) FROM orig")).scalar())
        missing = {
            c: float(con.execute(text(
                f"SELECT AVG(CASE WHEN {c} IS NULL THEN 1.0 ELSE 0.0 END) FROM orig")).scalar() or 0.0)
            for c in MISSING_FIELDS
        }

    gaps["expected"] = gaps["last_mi"] - gaps["first_mi"] + 1
    gaps["missing_months"] = gaps["expected"] - gaps["n_rows"]
    gap_loans = gaps[gaps["missing_months"] > 0]

    # Calendar months with no rows at all, between the first and last month loaded.
    missing_months: list[int] = []
    low_months: list[int] = []
    if len(per_month):
        mi = _month_index(per_month["period"])
        full = range(int(mi.min()), int(mi.max()) + 1)
        present = set(mi.astype(int))
        missing_months = [(m // 12) * 100 + m % 12 + 1 for m in full if m not in present]
        # Sudden drops vs. the median of the 3 previous months (partial loads). Trailing,
        # so the portfolio ramp-up in the first months of data is not flagged.
        med = per_month["n_rows"].shift(1).rolling(3, min_periods=3).median()
        low = per_month[per_month["n_rows"] < ROW_DROP_RATIO * med]
        low_months = [int(p) for p in low["period"]]

    return {
        "n_loans": n_loans,
        "n_perf_rows": int(per_month["n_rows"].sum()) if len(per_month) else 0,
        "duplicate_rows": int((dupes["n"] - 1).sum()) if len(dupes) else 0,
        "duplicate_examples": dupes.head(5).to_dict("records"),
        "orphan_perf_rows": orphans,
        "loans_with_gaps": int(len(gap_loans)),
        "gap_months_total": int(gap_loans["missing_months"].sum()),
        "gap_examples": gap_loans.head(5)[["loan_key", "missing_months"]].to_dict("records"),
        "missing_calendar_months": missing_months,
        "low_row_months": low_months,
        "missing_rate": missing,
    }


def write_report(res: dict, path: Path) -> None:
    lines = ["# RollGuard: data-quality report", "",
             f"* Loans: {res['n_loans']:,}; monthly performance rows: {res['n_perf_rows']:,}",
             "", "| check | result | status |", "|---|---|---|"]

    def row(name, value, ok):
        lines.append(f"| {name} | {value} | {'ok' if ok else 'FAIL' if ok is False else 'warn'} |")

    row("duplicate (loan, month) rows", res["duplicate_rows"], res["duplicate_rows"] == 0)
    row("performance rows without origination", res["orphan_perf_rows"],
        res["orphan_perf_rows"] == 0)
    row("loans with missing months", f"{res['loans_with_gaps']:,} "
        f"({res['gap_months_total']:,} months)", True if res["loans_with_gaps"] == 0 else None)
    row("calendar months with no data", ", ".join(map(str, res["missing_calendar_months"])) or "none",
        True if not res["missing_calendar_months"] else None)
    row("months with abnormally few rows", ", ".join(map(str, res["low_row_months"])) or "none",
        True if not res["low_row_months"] else None)
    for c, r in res["missing_rate"].items():
        row(f"missing {c} (after sentinel masking)", f"{r:.2%}", True if r <= MISSING_WARN else None)
    lines += ["", "ROWS-based window frames assume one row per loan per month; any `warn` on "
              "missing months means some 6-row label windows span more than 6 calendar months."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_data(cfg: Config, raise_on_error: bool = True) -> dict:
    """Run the checks, write reports/data_quality.md and fail on hard errors."""
    res = run_checks(get_engine(cfg))
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    write_report(res, cfg.report_dir / "data_quality.md")

    if res["loans_with_gaps"]:
        log.warning("%d loans have missing months (%d months in total)",
                    res["loans_with_gaps"], res["gap_months_total"])
    if res["missing_calendar_months"]:
        log.warning("Calendar months with no data: %s", res["missing_calendar_months"])
    if res["low_row_months"]:
        log.warning("Months with abnormally few rows: %s", res["low_row_months"])

    errors = []
    if res["duplicate_rows"]:
        errors.append(f"{res['duplicate_rows']} duplicate (loan, month) rows, "
                      f"e.g. {res['duplicate_examples'][:2]}")
    if res["orphan_perf_rows"]:
        errors.append(f"{res['orphan_perf_rows']} performance rows have no origination record")
    if errors and raise_on_error:
        raise DataQualityError("; ".join(errors))
    log.info("Data-quality checks done: %s", "errors found" if errors else "no hard errors")
    return res
