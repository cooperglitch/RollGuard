"""Build model-ready snapshot tables and 12-month payment sequences."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from .config import Config
from .ingest import get_engine
from .schema import CAT_FEATURES

log = logging.getLogger(__name__)
SQL_DIR = Path(__file__).parent / "sql"


def add_months(yyyymm: int, k: int) -> int:
    y, m = divmod(yyyymm, 100)
    t = y * 12 + (m - 1) + k
    return (t // 12) * 100 + t % 12 + 1


def render_sql(name: str, **params: int | str) -> str:
    sql = (SQL_DIR / name).read_text()
    return sql.format(**params)


def data_end(engine) -> int:
    with engine.connect() as con:
        return int(con.execute(text("SELECT MAX(period) FROM perf")).scalar())


# --------------------------------------------------------------------------- snapshots
def build_snapshots(cfg: Config) -> pd.DataFrame:
    """Run the point-in-time SQL, assign time splits, cache to parquet."""
    engine = get_engine(cfg)
    end_data = data_end(engine)
    last_obs = add_months(end_data, -cfg.horizon)   # label window must be fully observed
    start = min(s for s, _ in cfg.splits.values())
    end = min(max(e for _, e in cfg.splits.values()), last_obs)
    months = ",".join(str(int(m)) for m in cfg.snapshot_months)
    sql = render_sql("snapshot_features.sql", horizon=int(cfg.horizon), months=months,
                     start=int(start), end=int(end))
    log.info("Running snapshot feature SQL (%s..%s, data ends %s)...", start, end, end_data)
    df = pd.read_sql(text(sql), engine)

    df["split"] = None
    for name, (a, b) in cfg.splits.items():
        df.loc[df["period"].between(a, min(b, last_obs)), "split"] = name
    dropped = df["split"].isna().sum()
    df = df[df["split"].notna()].reset_index(drop=True)
    for c in CAT_FEATURES:
        df[c] = df[c].fillna("U").astype("category")
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    log.info("Snapshots: %d rows (%d outside splits dropped)\n%s", len(df), dropped,
             df.groupby("split", observed=True)[["y_90", "y_true"]].agg(["count", "mean"]))
    df.to_parquet(cfg.work_dir / "snapshots.parquet", index=False)
    return df


def load_snapshots(cfg: Config) -> pd.DataFrame:
    return pd.read_parquet(cfg.work_dir / "snapshots.parquet")


# --------------------------------------------------------------------------- panel
PANEL_SQL = """
SELECT p.loan_key, p.period, p.dlq,
       CASE WHEN p.cur_upb > 0 AND o.orig_upb > 0 THEN p.cur_upb * 1.0 / o.orig_upb END AS upb_ratio,
       p.cur_rate - o.orig_rate AS rate_delta,
       p.forb, p.assist_any, p.disaster, p.mod_flag, p.deferral, p.loan_age
FROM perf p JOIN orig o ON o.loan_key = p.loan_key
WHERE p.period <= {end}
ORDER BY p.loan_key, p.period
"""

SEQ_FEATURES = ["is_current", "is_30", "is_60", "is_90p", "upb_ratio", "rate_delta", "forb",
                "assist_any", "disaster", "mod_flag", "deferral", "age_scaled", "present"]


def build_panel(cfg: Config, end: int) -> pd.DataFrame:
    """Monthly panel used to cut payment-history sequences (cached)."""
    path = cfg.work_dir / "panel.parquet"
    if path.exists():
        return pd.read_parquet(path)
    engine = get_engine(cfg)
    log.info("Loading monthly panel for sequences...")
    chunks = []
    for ch in pd.read_sql(text(PANEL_SQL.format(end=int(end))), engine, chunksize=1_000_000):
        for c in ch.columns:
            if ch[c].dtype == "float64":
                ch[c] = ch[c].astype("float32")
            elif ch[c].dtype == "int64" and c not in ("loan_key", "period"):
                ch[c] = ch[c].astype("int16")
        chunks.append(ch)
    panel = pd.concat(chunks, ignore_index=True)
    panel.to_parquet(path, index=False)
    log.info("Panel: %d monthly rows", len(panel))
    return panel


def panel_matrix(panel: pd.DataFrame) -> np.ndarray:
    d = panel["dlq"].to_numpy()
    upb = panel["upb_ratio"].to_numpy(dtype=np.float32)
    upb = np.where(np.isnan(upb), 1.0, upb)
    rate = np.nan_to_num(panel["rate_delta"].to_numpy(dtype=np.float32))
    age = np.nan_to_num(panel["loan_age"].to_numpy(dtype=np.float32)) / 360.0
    cols = [d == 0, d == 1, d == 2, d >= 3, upb, rate,
            panel["forb"].to_numpy(), panel["assist_any"].to_numpy(),
            panel["disaster"].to_numpy(), panel["mod_flag"].to_numpy(),
            panel["deferral"].to_numpy(), age, np.ones(len(panel))]
    return np.column_stack(cols).astype(np.float32)


def cut_sequences(panel: pd.DataFrame, pmat: np.ndarray, snaps: pd.DataFrame,
                  seq_len: int) -> np.ndarray:
    """For each snapshot return the last `seq_len` months (ending at the snapshot month),
    left-padded with zeros. Shape (n, seq_len, n_features)."""
    idx = pd.DataFrame({"loan_key": panel["loan_key"].to_numpy(),
                        "period": panel["period"].to_numpy(),
                        "row": np.arange(len(panel))})
    pos = snaps[["loan_key", "period"]].merge(idx, on=["loan_key", "period"], how="left")["row"]
    if pos.isna().any():
        raise ValueError("Some snapshots are missing from the panel")
    pos = pos.to_numpy(dtype=np.int64)
    offs = np.arange(-seq_len + 1, 1)
    J = pos[:, None] + offs[None, :]
    Jc = np.clip(J, 0, len(panel) - 1)
    keys = panel["loan_key"].to_numpy()
    mask = (J >= 0) & (keys[Jc] == snaps["loan_key"].to_numpy()[:, None])
    seq = pmat[Jc] * mask[..., None]
    return seq.astype(np.float32)
