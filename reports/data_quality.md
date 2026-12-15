# RollGuard: data-quality report

* Loans: 400,000; monthly performance rows: 22,514,568

| check | result | status |
|---|---|---|
| duplicate (loan, month) rows | 0 | ok |
| performance rows without origination | 0 | ok |
| loans with missing months | 3 (5 months) | warn |
| calendar months with no data | none | ok |
| months with abnormally few rows | none | ok |
| missing fico (after sentinel masking) | 0.02% | ok |
| missing orig_dti (after sentinel masking) | 4.05% | ok |
| missing orig_ltv (after sentinel masking) | 0.00% | ok |
| missing orig_cltv (after sentinel masking) | 0.00% | ok |

ROWS-based window frames assume one row per loan per month; any `warn` on missing months means some 6-row label windows span more than 6 calendar months.
