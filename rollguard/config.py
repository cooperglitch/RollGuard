"""Central configuration. Every value can be overridden from the CLI (see run_pipeline.py)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # ---- paths -------------------------------------------------------------
    raw_dir: Path = ROOT / "data" / "raw"
    work_dir: Path = ROOT / "data" / "work"
    report_dir: Path = ROOT / "reports"
    db_url: str = os.environ.get(
        "ROLLGUARD_DB_URL", f"sqlite:///{(ROOT / 'data' / 'rollguard.db').as_posix()}"
    )

    # ---- sampling ----------------------------------------------------------
    # Fraction of loans kept at ingest (deterministic hash on loan id). 1.0 = all.
    loan_fraction: float = 1.0
    # Negatives kept in the TRAINING split only (positives always kept);
    # dropped negatives are compensated with sample weights so PDs stay unbiased.
    train_neg_rate: float = 0.35

    # ---- problem definition ------------------------------------------------
    horizon: int = 6            # months ahead we forecast a 90+ DPD roll
    seq_len: int = 12           # months of payment history fed to the GRU
    snapshot_months: tuple = (3, 6, 9, 12)   # observation dates (calendar months)
    target: str = "y_true"      # "y_true" = 90+ DPD excluding forbearance; "y_90" = raw 90+ DPD

    # Time-based splits on the observation (snapshot) month, YYYYMM inclusive.
    # Each split starts >= `horizon` months after the previous one ends, so no
    # label window overlaps the next split (embargo against temporal leakage).
    splits: dict = field(default_factory=lambda: {
        "train":    (201503, 201806),
        "valid":    (201812, 201906),
        "covid":    (202003, 202012),
        "recovery": (202103, 202106),
    })
    # Snapshots used to re-fit calibration before scoring the "recovery" split. Must end
    # >= `horizon` months before recovery starts, i.e. outcomes a lender would actually
    # have observed at deployment time (202009 + 6 months = 202103).
    recal_window: tuple = (202006, 202009)

    # ---- modelling ---------------------------------------------------------
    lgb_trials: int = 30
    xgb_trials: int = 15
    gru_epochs: int = 10
    gru_hidden: int = 64
    gru_batch: int = 1024
    seed: int = 42

    @property
    def fig_dir(self) -> Path:
        return self.report_dir / "figures"

    def ensure_dirs(self) -> None:
        for d in (self.work_dir, self.report_dir, self.fig_dir):
            d.mkdir(parents=True, exist_ok=True)


# Freddie Mac zero-balance codes that represent a credit loss / default exit.
# 02 third-party sale, 03 short sale or charge-off, 09 REO disposition, 15 note sale.
DEFAULT_ZB_CODES = ("02", "03", "09", "15")
