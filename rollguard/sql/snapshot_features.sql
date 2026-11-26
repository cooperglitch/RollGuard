-- Point-in-time snapshot features + forward-looking labels.
-- Runs unchanged on MySQL 8+ and SQLite 3.28+ (both support window functions).
--
-- Leakage rules enforced here:
--   * every FEATURE uses a frame ending at CURRENT ROW (history only);
--   * every LABEL uses a frame starting at 1 FOLLOWING (future only);
--   * the state-level rates use only the snapshot month itself.
-- Python fills {horizon}, {months}, {start}, {end} with validated integers.

WITH base AS (
    SELECT
        p.loan_key, p.period, p.mi, p.mon, p.dlq, p.cur_upb, p.cur_rate,
        p.loan_age, p.rem_months, p.eltv, p.mod_flag, p.deferral,
        p.forb, p.assist_any, p.disaster, p.zb_code,
        CASE WHEN p.zb_code IN ('02', '03', '09', '15') THEN 1 ELSE 0 END AS zb_default,
        CASE WHEN p.zb_code IS NOT NULL THEN 1 ELSE 0 END AS terminated,
        LAG(p.dlq, 1)     OVER (PARTITION BY p.loan_key ORDER BY p.period) AS dlq_lag1,
        LAG(p.cur_upb, 6) OVER (PARTITION BY p.loan_key ORDER BY p.period) AS upb_lag6
    FROM perf p
),
feat AS (
    SELECT
        b.*,
        MAX(dlq) OVER (PARTITION BY loan_key ORDER BY period
                       ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)            AS max_dlq_12m,
        MAX(dlq) OVER (PARTITION BY loan_key ORDER BY period
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)     AS max_dlq_ever,
        SUM(CASE WHEN dlq >= 1 THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)                 AS n_dlq_12m,
        SUM(CASE WHEN dlq >= 2 THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)                 AS n_60_12m,
        SUM(CASE WHEN dlq > dlq_lag1 THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)                 AS n_rollfwd_12m,
        SUM(CASE WHEN dlq < dlq_lag1 THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)                 AS n_cure_12m,
        SUM(forb) OVER (PARTITION BY loan_key ORDER BY period
                        ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)           AS n_forb_12m,
        SUM(assist_any) OVER (PARTITION BY loan_key ORDER BY period
                              ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)     AS n_assist_12m,
        COUNT(*) OVER (PARTITION BY loan_key ORDER BY period
                       ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)            AS n_obs_12m,
        MAX(mod_flag) OVER (PARTITION BY loan_key ORDER BY period
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ever_mod,

        -- LABELS (future only) ------------------------------------------------
        -- y_90  : reaches 90+ DPD or exits with a loss within the horizon.
        -- y_true: same, but a 90+ month reported while in forbearance / under a
        --         disaster flag does not count unless the loan exits with a loss.
        MAX(CASE WHEN dlq >= 3 OR zb_default = 1 THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 1 FOLLOWING AND {horizon} FOLLOWING)          AS y_90,
        MAX(CASE WHEN zb_default = 1
                   OR (dlq >= 3 AND forb = 0 AND disaster = 0) THEN 1 ELSE 0 END)
            OVER (PARTITION BY loan_key ORDER BY period
                  ROWS BETWEEN 1 FOLLOWING AND {horizon} FOLLOWING)          AS y_true,
        MAX(forb) OVER (PARTITION BY loan_key ORDER BY period
                        ROWS BETWEEN 1 FOLLOWING AND {horizon} FOLLOWING)    AS forb_in_window
    FROM base b
),
state_month AS (
    SELECT o.state, b.period,
           AVG(CASE WHEN b.dlq >= 1 THEN 1.0 ELSE 0.0 END) AS state_dlq30_rate,
           AVG(b.forb * 1.0)                               AS state_forb_rate
    FROM base b
    JOIN orig o ON o.loan_key = b.loan_key
    WHERE b.terminated = 0
    GROUP BY o.state, b.period
)
SELECT
    f.loan_key, f.period, f.mi,
    -- origination attributes
    o.fico, o.orig_dti, o.orig_ltv, o.orig_cltv, o.orig_rate, o.orig_upb, o.orig_term,
    o.mi_pct, o.n_borrowers, o.n_units, o.fthb, o.vintage,
    o.occupancy, o.channel, o.prop_type, o.purpose, o.state,
    -- behavioural, point-in-time
    f.dlq AS dlq_now, f.dlq_lag1, f.max_dlq_12m, f.max_dlq_ever, f.n_dlq_12m, f.n_60_12m,
    f.n_rollfwd_12m, f.n_cure_12m, f.n_forb_12m, f.n_assist_12m,
    f.forb AS forb_now, f.assist_any AS assist_now, f.disaster AS disaster_now,
    f.ever_mod, f.deferral AS deferral_now, f.loan_age, f.rem_months, f.eltv, f.n_obs_12m,
    CASE WHEN f.cur_upb > 0 AND o.orig_upb > 0 THEN f.cur_upb * 1.0 / o.orig_upb END AS upb_ratio,
    CASE WHEN f.cur_upb > 0 AND f.upb_lag6 > 0 THEN f.cur_upb * 1.0 / f.upb_lag6 END AS upb_chg_6m,
    f.cur_rate - o.orig_rate AS rate_delta,
    sm.state_dlq30_rate, sm.state_forb_rate,
    -- labels
    COALESCE(f.y_90, 0) AS y_90, COALESCE(f.y_true, 0) AS y_true,
    COALESCE(f.forb_in_window, 0) AS forb_in_window
FROM feat f
JOIN orig o ON o.loan_key = f.loan_key
LEFT JOIN state_month sm ON sm.state = o.state AND sm.period = f.period
WHERE f.mon IN ({months})
  AND f.period BETWEEN {start} AND {end}
  AND f.dlq < 3            -- population: loans not yet 90+ DPD
  AND f.terminated = 0     -- still active at the snapshot
