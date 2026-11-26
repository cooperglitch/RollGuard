-- Month-to-month delinquency transition counts for the Markov roll-rate baseline.
-- States: 0 current, 1 = 30 DPD, 2 = 60 DPD, 3 = 90+ DPD / loss exit (absorbing),
--         4 = paid off / other exit (absorbing). Segmented by FICO band.
WITH t AS (
    SELECT
        p.loan_key, p.period,
        CASE WHEN p.zb_code IN ('02', '03', '09', '15') OR p.dlq >= 3 THEN 3
             WHEN p.zb_code IS NOT NULL THEN 4
             WHEN p.dlq = 2 THEN 2
             WHEN p.dlq = 1 THEN 1
             ELSE 0 END AS s,
        CASE WHEN o.fico IS NULL THEN 'unknown'
             WHEN o.fico < 660 THEN 'fico<660'
             WHEN o.fico < 720 THEN 'fico 660-719'
             ELSE 'fico 720+' END AS seg
    FROM perf p
    JOIN orig o ON o.loan_key = p.loan_key
),
u AS (
    SELECT seg, period, s,
           LEAD(s) OVER (PARTITION BY loan_key ORDER BY period) AS s_next
    FROM t
)
SELECT seg, s, s_next, COUNT(*) AS n
FROM u
WHERE s_next IS NOT NULL AND s < 3
  AND period BETWEEN {start} AND {end}
GROUP BY seg, s, s_next
