"""Parse Freddie Mac sample files and load them into a relational database (MySQL or SQLite).

Tables created:
  orig(loan_key PK, loan_id, vintage, ...origination attributes...)
  perf(loan_key, period, mi, mon, cur_upb, dlq, ..., forb, assist_any, disaster)
"""
from __future__ import annotations

import logging
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from .config import Config
from .schema import ORIG_COLS, ORIG_KEEP, SVCG_COLS, SVCG_KEEP

log = logging.getLogger(__name__)

SVCG_CHUNK = 500_000


def get_engine(cfg: Config) -> Engine:
    engine = create_engine(cfg.db_url)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _fast_sqlite(dbapi_conn, _):  # bulk-load friendly settings
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=OFF")
            cur.execute("PRAGMA synchronous=OFF")
            cur.execute("PRAGMA temp_store=MEMORY")
            cur.execute("PRAGMA cache_size=-512000")
            cur.close()
    return engine


# --------------------------------------------------------------------------- parsing
def _layout(path: Path, names: list[str]) -> list[str]:
    with open(path, encoding="latin-1") as f:
        n = f.readline().rstrip("\r\n").count("|") + 1
    if n != len(names):
        log.warning("%s has %d columns, layout has %d: check the Freddie Mac user guide "
                    "if fields look shifted.", path.name, n, len(names))
    return names[:n] + [f"extra_{i}" for i in range(max(0, n - len(names)))]


def _read(path: Path, names: list[str], keep: list[str], chunksize=None):
    cols = _layout(path, names)
    return pd.read_csv(path, sep="|", header=None, names=cols, dtype=str,
                       usecols=[c for c in keep if c in cols], keep_default_na=False,
                       encoding="latin-1", chunksize=chunksize)


def _num(s: pd.Series, sentinels=()) -> pd.Series:
    x = pd.to_numeric(s.str.strip(), errors="coerce")
    return x.mask(x.isin(sentinels)) if sentinels else x


def _keep_loan(loan_ids: pd.Series, frac: float) -> np.ndarray:
    if frac >= 1.0:
        return np.ones(len(loan_ids), dtype=bool)
    h = np.fromiter((zlib.crc32(s.encode()) % 10_000 for s in loan_ids), dtype=np.int64,
                    count=len(loan_ids))
    return h < int(frac * 10_000)


def clean_orig(df: pd.DataFrame) -> pd.DataFrame:
    for c in ORIG_KEEP:
        if c not in df:
            df[c] = ""
    out = pd.DataFrame({"loan_id": df["loan_id"].str.strip()})
    out["first_pay_date"] = _num(df["first_pay_date"]).astype("Int64")
    out["vintage"] = (out["first_pay_date"] // 100).astype("Int64")
    out["fico"] = _num(df["fico"], (9999,))
    out["fthb"] = df["fthb_flag"].str.strip().map({"Y": 1.0, "N": 0.0})
    out["mi_pct"] = _num(df["mi_pct"], (999,))
    out["n_units"] = _num(df["n_units"], (99,))
    out["orig_cltv"] = _num(df["orig_cltv"], (999,))
    out["orig_dti"] = _num(df["orig_dti"], (999,))
    out["orig_upb"] = _num(df["orig_upb"])
    out["orig_ltv"] = _num(df["orig_ltv"], (999,))
    out["orig_rate"] = _num(df["orig_rate"])
    out["orig_term"] = _num(df["orig_term"])
    out["n_borrowers"] = _num(df["n_borrowers"], (99,))
    for c, unknown in [("occupancy", "9"), ("channel", "9"), ("prop_type", "99"),
                       ("purpose", "9"), ("state", "")]:
        v = df[c].str.strip()
        out[c] = v.where(v != unknown, "U").replace("", "U")
    return out


def clean_svcg(df: pd.DataFrame, key_map: dict) -> pd.DataFrame:
    for c in SVCG_KEEP:
        if c not in df:
            df[c] = ""
    out = pd.DataFrame({"loan_key": df["loan_id"].str.strip().map(key_map)})
    out["period"] = _num(df["period"]).astype("Int64")
    out = out[out["loan_key"].notna() & out["period"].notna()].copy()
    df = df.loc[out.index]
    out["loan_key"] = out["loan_key"].astype(np.int64)
    out["period"] = out["period"].astype(np.int64)
    out["mon"] = out["period"] % 100
    out["mi"] = (out["period"] // 100) * 12 + out["mon"] - 1    # month index for arithmetic

    dlq = df["dlq_status"].str.strip()
    out["dlq"] = pd.to_numeric(dlq.replace({"RA": "99"}), errors="coerce").fillna(0).astype(np.int64)
    zb = df["zb_code"].str.strip()
    out["zb_code"] = zb.where(zb != "", None)
    upb = _num(df["cur_upb"])
    # Freddie Mac masks UPB as 0 for the first months after origination; 0 on a live loan = unknown.
    out["cur_upb"] = upb.mask((upb == 0) & out["zb_code"].isna())
    out["loan_age"] = _num(df["loan_age"])
    out["rem_months"] = _num(df["rem_months"])
    out["cur_rate"] = _num(df["cur_rate"])
    out["eltv"] = _num(df["eltv"], (999,))
    out["mod_flag"] = df["mod_flag"].str.strip().isin(["Y", "P"]).astype(np.int8)
    out["step_mod"] = df["step_mod_flag"].str.strip().eq("Y").astype(np.int8)
    out["deferral"] = df["payment_deferral"].str.strip().isin(["Y", "P"]).astype(np.int8)
    out["disaster"] = df["dlq_disaster"].str.strip().eq("Y").astype(np.int8)
    assist = df["assist_status"].str.strip()
    out["forb"] = assist.eq("F").astype(np.int8)
    out["assist_any"] = assist.isin(["F", "R", "T"]).astype(np.int8)
    return out


# --------------------------------------------------------------------------- loading
def _year(p: Path) -> str:
    m = re.search(r"(\d{4})", p.stem)
    return m.group(1) if m else p.stem


def ingest(cfg: Config) -> None:
    orig_files = sorted(cfg.raw_dir.glob("*orig*.txt"))
    # Performance files: sample_perf_YYYY.txt (2026+ releases) or sample_svcg_YYYY.txt (older).
    svcg_files = {_year(p): p for p in sorted([*cfg.raw_dir.glob("*svcg*.txt"),
                                               *cfg.raw_dir.glob("*perf*.txt")])}
    if not orig_files:
        raise FileNotFoundError(
            f"No *orig*.txt files in {cfg.raw_dir}. Download the Freddie Mac sample files "
            "(see README) or run scripts/make_synthetic.py.")

    engine = get_engine(cfg)
    with engine.begin() as con:
        for t in ("perf", "orig"):
            con.execute(text(f"DROP TABLE IF EXISTS {t}"))

    next_key = 0
    n_loans = n_rows = 0
    for of in orig_files:
        year = _year(of)
        orig = clean_orig(_read(of, ORIG_COLS, ORIG_KEEP))
        orig = orig[_keep_loan(orig["loan_id"], cfg.loan_fraction)].reset_index(drop=True)
        orig.insert(0, "loan_key", np.arange(next_key, next_key + len(orig), dtype=np.int64))
        next_key += len(orig)
        orig.to_sql("orig", engine, if_exists="append", index=False, chunksize=20_000)
        key_map = dict(zip(orig["loan_id"], orig["loan_key"]))
        n_loans += len(orig)

        sf = svcg_files.get(year)
        if sf is None:
            log.warning("No performance file for vintage %s", year)
            continue
        for chunk in _read(sf, SVCG_COLS, SVCG_KEEP, chunksize=SVCG_CHUNK):
            perf = clean_svcg(chunk, key_map)
            perf.to_sql("perf", engine, if_exists="append", index=False, chunksize=50_000)
            n_rows += len(perf)
        log.info("vintage %s: %d loans loaded (running totals %d loans, %d monthly rows)",
                 year, len(orig), n_loans, n_rows)

    with engine.begin() as con:
        con.execute(text("CREATE UNIQUE INDEX ix_orig_key ON orig (loan_key)"))
        con.execute(text("CREATE INDEX ix_perf_key ON perf (loan_key, period)"))
        con.execute(text("CREATE INDEX ix_perf_period ON perf (period)"))
    log.info("Ingest complete: %d loans, %d monthly performance rows", n_loans, n_rows)
