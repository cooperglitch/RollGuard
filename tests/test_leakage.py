"""Point-in-time guarantees of the snapshot SQL.

The core claim of RollGuard is that no feature can see the future. These tests prove it by
changing or deleting everything after a cutoff month and checking that every feature of every
snapshot up to that month is bit-for-bit unchanged, while the labels do change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from rollguard.features import add_months, render_sql
from rollguard.ingest import get_engine

LABELS = ["y_90", "y_true", "forb_in_window"]
CUTOFF = 201906          # snapshots up to here must not depend on anything later
START = 201503


def snapshot_frame(cfg, start=START, end=CUTOFF, horizon=None) -> pd.DataFrame:
    sql = render_sql("snapshot_features.sql", horizon=int(horizon or cfg.horizon),
                     months="3,6,9,12", start=int(start), end=int(end))
    engine = get_engine(cfg)
    try:
        df = pd.read_sql(text(sql), engine)
    finally:
        engine.dispose()
    return df.sort_values(["loan_key", "period"]).reset_index(drop=True)


def features_of(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=LABELS)


def mutate_future(cfg, how: str) -> None:
    engine = get_engine(cfg)
    with engine.begin() as con:
        if how == "delete":
            con.execute(text(f"DELETE FROM perf WHERE period > {CUTOFF}"))
        elif how == "scramble":
            # Turn every future month into a 90+ DPD month in forbearance with a new balance.
            con.execute(text(f"""
                UPDATE perf SET dlq = 3, forb = 1, assist_any = 1, disaster = 1,
                       cur_upb = COALESCE(cur_upb, 0) * 0.5 + 1, cur_rate = 9.99, mod_flag = 1
                WHERE period > {CUTOFF}"""))
    engine.dispose()


@pytest.mark.parametrize("how", ["delete", "scramble"])
def test_features_ignore_the_future(cfg, how):
    before = snapshot_frame(cfg)
    assert len(before) > 1000, "synthetic data too small for a meaningful test"

    mutate_future(cfg, how)
    after = snapshot_frame(cfg)

    # Same population (population filters only look at the snapshot month)...
    pd.testing.assert_frame_equal(before[["loan_key", "period"]], after[["loan_key", "period"]])
    # ...and identical features.
    pd.testing.assert_frame_equal(features_of(before), features_of(after), check_exact=True)


def test_labels_do_use_the_future(cfg):
    """Sanity check that the test above has teeth: labels near the cutoff must change."""
    before = snapshot_frame(cfg)
    mutate_future(cfg, "scramble")
    after = snapshot_frame(cfg)
    near = before["period"] > add_months(CUTOFF, -cfg.horizon)
    changed = (before.loc[near, "y_90"] != after.loc[near, "y_90"]).mean()
    assert changed > 0.5


def test_labels_match_independent_computation(cfg):
    """y_90 recomputed in pandas: any 90+ DPD or loss exit in the next `horizon` rows."""
    snaps = snapshot_frame(cfg, end=201812)
    engine = get_engine(cfg)
    perf = pd.read_sql(text("SELECT loan_key, period, dlq, zb_code FROM perf"), engine)
    engine.dispose()
    perf = perf.sort_values(["loan_key", "period"]).reset_index(drop=True)
    bad = ((perf["dlq"] >= 3) | perf["zb_code"].isin(["02", "03", "09", "15"])).astype(int)

    g = bad.groupby(perf["loan_key"])
    future = pd.concat([g.shift(-k) for k in range(1, cfg.horizon + 1)], axis=1).max(axis=1)
    perf["y_90_ref"] = future.fillna(0).astype(int)

    merged = snaps.merge(perf[["loan_key", "period", "y_90_ref"]], on=["loan_key", "period"])
    assert len(merged) == len(snaps)
    np.testing.assert_array_equal(merged["y_90"].to_numpy(), merged["y_90_ref"].to_numpy())


def test_snapshot_population_is_point_in_time(cfg):
    snaps = snapshot_frame(cfg)
    assert (snaps["dlq_now"] < 3).all(), "population must exclude loans already 90+ DPD"
    assert snaps["period"].mod(100).isin([3, 6, 9, 12]).all()
    assert (snaps["n_obs_12m"] <= 12).all()
