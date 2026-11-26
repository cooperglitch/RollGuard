# RollGuard: early-warning delinquency forecasting on Freddie Mac loan data

RollGuard predicts which performing mortgages will **roll into 90+ days past due (DPD) within
the next 6 months**, using 12 months of payment behaviour. It is built on the public
**Freddie Mac Single-Family Loan-Level Dataset**: real US mortgages with monthly payment status.

The project focuses on the parts that matter in production credit risk:

| Theme | What RollGuard does |
|---|---|
| **SQL & data quality** | Loads raw pipe-delimited files into MySQL (or SQLite); builds every feature with SQL window functions whose frames end at the snapshot month, and every label with frames that start the month after. That makes leakage structurally impossible. Handles Freddie Mac sentinels (9999 FICO, 999 DTI/LTV), masked early-life balances and `RA` (REO) status codes. |
| **Champion vs challengers** | Markov roll-rate baseline → WoE logistic scorecard (with IV and scorecard points) → XGBoost → LightGBM → GRU on monthly payment sequences → a LightGBM+GRU hybrid. |
| **Imbalanced data** | 90+ DPD rolls are about 1% of snapshots. Negatives are down-sampled with compensating weights, class weights are tuned, and models are compared on **PR-AUC**, recall@top-5%, Gini and KS, not accuracy. |
| **Validation** | Purely out-of-time: train 2015–18, validate 2018–19, test on 2020 (COVID) and 2021 (recovery). Six-month embargo gaps stop label windows overlapping. Optuna tuning uses the validation window only. |
| **COVID stress test** | Separates **forbearance** (payment pauses reported as delinquency) from **true default**, measures drift with PSI, and re-calibrates PDs on 2020 H1 to fix 2021 calibration. |
| **Explainability** | Exact TreeSHAP values from LightGBM, global driver ranking and **per-borrower reason codes** (top 3 drivers of each risky account), as lenders need for adverse-action notices. |

## Pipeline

```
Freddie Mac files ─► ingest.py ─► MySQL: orig, perf (15M+ rows)
                                    │
             sql/snapshot_features.sql (window functions, point-in-time)
                                    │
                 snapshots.parquet (one row per loan × quarter-end)
                                    │
   ┌──────────┬──────────┬──────────┴─┬───────────┬──────────────┐
 Markov    WoE score-  XGBoost     LightGBM     GRU on 12-month
 roll-rate  card                    (Optuna)     payment sequences
   └──────────┴──────────┴──────┬─────┴───────────┴──────────────┘
              Platt calibration │ hybrid = log-odds blend (LightGBM, GRU)
                                ▼
       report.py: metrics, PR curves, COVID stress test, PSI, SHAP, reason codes
```

## 1. Get the data (free)

1. Register at Freddie Mac's Single-Family Loan-Level Dataset page
   (search "Freddie Mac single family loan-level dataset") and sign in.
2. Download the **sample** files (`sample_YYYY.zip`, 50,000 loans per vintage) for
   **2014 through 2021**, the vintages used by the default splits.
3. Unzip so that `data/raw/` contains `sample_orig_2014.txt`, `sample_svcg_2014.txt`, ... ,
   `sample_svcg_2021.txt`.

The dataset licence does not allow redistribution, so `data/` is git-ignored. Never commit it.

## 2. Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

## 3. Run

```bash
# SQLite (zero setup)
python run_pipeline.py

# or MySQL 8+
python run_pipeline.py --db "mysql+pymysql://user:password@localhost/rollguard"

# re-run only later steps
python run_pipeline.py --steps train,report

# quicker experiment on 30% of loans
python run_pipeline.py --loan-fraction 0.3
```

Outputs:

* `reports/results.md`: model comparison, stress test, PSI, SHAP, reason-code examples
* `reports/metrics.json`: all numbers in machine-readable form
* `reports/figures/`: PR curves, roll-rate matrix, feature drift, recalibration, SHAP
* `reports/reason_codes_top200.csv`: top 3 risk drivers per high-risk borrower
* `data/work/models/`: LightGBM/XGBoost/GRU weights, scorecard points table, IV table, transition matrices

Runtime on a laptop with the full 8-vintage sample (~400k loans): ingest + SQL features
≈ 15–30 min (SQLite), training ≈ 30–60 min. Use `--loan-fraction` to iterate faster.

## Smoke test without downloading anything

```bash
python scripts/make_synthetic.py --out data/synthetic --loans-per-year 6000
python run_pipeline.py --raw-dir data/synthetic --db sqlite:///data/synthetic.db \
    --work-dir data/synthetic_work --report-dir reports_synthetic --fast
```

The synthetic data mimics the file format and the COVID-forbearance mechanics. **Its metrics
are meaningless.** It only proves that the code runs.

## Design notes (interview talking points)

* **Why PR-AUC?** At about 1% prevalence, ROC-AUC looks excellent even for weak models. PR-AUC
  and recall@top-5% reflect how useful the model is to a collections team with fixed capacity.
* **Leakage controls:** SQL window frames (`… AND CURRENT ROW` for features,
  `1 FOLLOWING AND 6 FOLLOWING` for labels), time-ordered splits with 6-month embargoes,
  snapshots only where the full 6-month outcome window is observed, and the state-level
  delinquency rate computed from the snapshot month only.
* **Forbearance:** under the CARES Act, borrowers in forbearance were reported delinquent
  while not paying. Training on raw 90+ DPD would teach the model that a policy event is
  credit risk. `y_true` excludes 90+ months under forbearance or disaster flags unless the
  loan later exits with a loss.
* **Calibration:** class weights and negative sampling distort raw scores, so every model is
  Platt-calibrated on the validation window. Population shift (2020) breaks calibration again,
  which the recalibration experiment quantifies.
* **Why a Markov baseline?** Roll-rate matrices are what many credit teams already use. A new
  model has to beat the existing process, not just a dummy classifier.

## Project layout

```
rollguard/
  config.py            splits, horizon, tuning budgets
  schema.py            Freddie Mac file layouts, feature lists, reason-code text
  ingest.py            parse + clean + load to MySQL/SQLite
  sql/snapshot_features.sql   point-in-time features and labels (window functions)
  sql/roll_rates.sql          transition counts for the Markov baseline
  features.py          snapshot extraction, monthly panel, sequence cutting
  markov.py            roll-rate model
  scorecard.py         WoE binning, IV, logistic scorecard, points table
  gbm.py               LightGBM / XGBoost + Optuna
  seq_model.py         GRU + static MLP (PyTorch)
  metrics.py           PR-AUC, Gini, KS, ECE, PSI, Platt scaling
  train.py             trains everything, writes calibrated predictions
  report.py            stress test, figures, SHAP, reason codes, results.md
run_pipeline.py        CLI entry point
scripts/make_synthetic.py   format-faithful synthetic data for smoke tests
```
