# RollGuard: results

Target: **y_true** = loan reaches 90+ DPD (or exits with a loss) within 6 months, excluding 90+ months reported under forbearance / disaster relief.

All probabilities are Platt-calibrated on the validation split. Discrimination metrics (PR-AUC, Gini, KS) are unaffected by calibration.

## 1. Model comparison (out-of-time)

| split | model | n | bad_rate | pr_auc | roc_auc | gini | ks | recall@5% | lift@10% | brier | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| valid | Markov roll-rate | 612485 | 0.002 | 0.233 | 0.880 | 0.759 | 0.647 | 0.694 | 7.359 | 0.002 | 0.000 |
| valid | WoE logistic scorecard | 612485 | 0.002 | 0.301 | 0.942 | 0.884 | 0.773 | 0.817 | 8.533 | 0.002 | 0.000 |
| valid | XGBoost | 612485 | 0.002 | 0.334 | 0.943 | 0.886 | 0.778 | 0.824 | 8.611 | 0.002 | 0.000 |
| valid | LightGBM | 612485 | 0.002 | 0.332 | 0.942 | 0.884 | 0.779 | 0.824 | 8.611 | 0.002 | 0.000 |
| valid | GRU (sequences) | 612485 | 0.002 | 0.326 | 0.944 | 0.888 | 0.773 | 0.820 | 8.554 | 0.002 | 0.000 |
| valid | Hybrid LightGBM+GRU | 612485 | 0.002 | 0.338 | 0.945 | 0.890 | 0.779 | 0.822 | 8.626 | 0.002 | 0.000 |
| covid | Markov roll-rate | 820621 | 0.002 | 0.041 | 0.833 | 0.665 | 0.569 | 0.620 | 6.562 | 0.003 | 0.004 |
| covid | WoE logistic scorecard | 820621 | 0.002 | 0.065 | 0.885 | 0.769 | 0.656 | 0.700 | 7.436 | 0.002 | 0.003 |
| covid | XGBoost | 820621 | 0.002 | 0.092 | 0.881 | 0.762 | 0.657 | 0.701 | 7.474 | 0.002 | 0.003 |
| covid | LightGBM | 820621 | 0.002 | 0.081 | 0.888 | 0.777 | 0.661 | 0.706 | 7.526 | 0.002 | 0.003 |
| covid | GRU (sequences) | 820621 | 0.002 | 0.122 | 0.887 | 0.773 | 0.660 | 0.700 | 7.466 | 0.002 | 0.002 |
| covid | Hybrid LightGBM+GRU | 820621 | 0.002 | 0.112 | 0.892 | 0.784 | 0.665 | 0.706 | 7.586 | 0.002 | 0.002 |
| recovery | Markov roll-rate | 370794 | 0.001 | 0.077 | 0.843 | 0.687 | 0.581 | 0.631 | 6.511 | 0.001 | 0.001 |
| recovery | WoE logistic scorecard | 370794 | 0.001 | 0.095 | 0.923 | 0.847 | 0.733 | 0.771 | 8.200 | 0.001 | 0.002 |
| recovery | XGBoost | 370794 | 0.001 | 0.122 | 0.921 | 0.843 | 0.726 | 0.773 | 8.111 | 0.001 | 0.002 |
| recovery | LightGBM | 370794 | 0.001 | 0.121 | 0.922 | 0.845 | 0.730 | 0.776 | 8.156 | 0.001 | 0.001 |
| recovery | GRU (sequences) | 370794 | 0.001 | 0.152 | 0.912 | 0.824 | 0.744 | 0.791 | 8.289 | 0.001 | 0.001 |
| recovery | Hybrid LightGBM+GRU | 370794 | 0.001 | 0.154 | 0.921 | 0.841 | 0.742 | 0.782 | 8.289 | 0.001 | 0.001 |

![PR curve valid](figures/pr_curve_valid.png)

![PR curve covid](figures/pr_curve_covid.png)

**Headline:** on validation the hybrid model lifts PR-AUC from 0.301 (WoE scorecard) to 0.338, Gini 0.884 to 0.890, KS 0.773 to 0.779.

Confusion matrix, hybrid model, flagging the riskiest 5% (validation, PD threshold 0.0024):

|  | predicted good | predicted bad |
|---|---|---|
| actual good | 581612 | 29476 |
| actual bad | 249 | 1148 |

## 2. COVID stress test

* In 2020 snapshots, 17,085 loans reached 90+ DPD within 6 months but only 1,338 were true defaults: **92.2%** of 90+ DPD flags were forbearance-driven (payment pauses, not credit losses).
* Hybrid PR-AUC against the raw 90+ DPD label: 0.335; against true default: 0.112. Raw 90+ DPD in 2020 is dominated by forbearance that is already visible in the features (`forb_now`), so scoring well on it measures the relief programme, not credit risk. That is why the model is trained and judged on `y_true`.
* Among 2020 loans entering forbearance in the window, 54.4% hit 90+ DPD but only 1.6% truly defaulted.

Score stability vs training population (PSI < 0.10 stable, 0.10-0.25 monitor, > 0.25 significant shift):

| split | score_psi_hybrid | score_psi_lightgbm |
|---|---|---|
| valid | 0.014 | 0.003 |
| covid | 0.067 | 0.034 |
| recovery | 0.068 | 0.038 |

![Feature PSI](figures/feature_psi_covid.png)


Re-calibration (Platt re-fit on 202006-202009 snapshots, the latest window whose outcomes are fully known before 2021, evaluated on 2021 H1). Calibration improved: ECE 0.00098 → 0.00050, mean PD 0.0022 → 0.0011 vs observed 0.0012.

| version | observed_rate | mean_pd | brier | ece |
|---|---|---|---|---|
| pre-COVID calibration | 0.00121 | 0.00217 | 0.00118 | 0.00098 |
| re-calibrated | 0.00121 | 0.00108 | 0.00114 | 0.00050 |

![Recalibration](figures/recalibration_2021.png)

## 3. Roll-rate baseline

![Roll rates](figures/roll_rate_matrix.png)

## 4. Explainability

![SHAP](figures/shap_importance.png)

![SHAP beeswarm](figures/shap_beeswarm.png)

Per-borrower reason codes (top 3 SHAP drivers) for the 200 riskiest accounts: `reports/reason_codes_top200.csv`. Example:

| period | raw_score | reason_1 | reason_2 | reason_3 |
|---|---|---|---|---|
| 202003 | 0.861 | dlq_now=2 (currently delinquent) | max_dlq_ever=2 (worst delinquency since origination) | n_dlq_12m=4 (months delinquent in last 12) |
| 202009 | 0.844 | dlq_now=2 (currently delinquent) | max_dlq_ever=12 (worst delinquency since origination) | n_dlq_12m=12 (months delinquent in last 12) |
| 202003 | 0.839 | dlq_now=2 (currently delinquent) | max_dlq_ever=2 (worst delinquency since origination) | n_dlq_12m=3 (months delinquent in last 12) |
| 202003 | 0.830 | dlq_now=2 (currently delinquent) | max_dlq_ever=5 (worst delinquency since origination) | fico=662.0 (credit score at origination) |
| 202003 | 0.826 | dlq_now=2 (currently delinquent) | max_dlq_ever=2 (worst delinquency since origination) | n_dlq_12m=4 (months delinquent in last 12) |

## 5. Scorecard information value (top 10)

| feature | IV |
|---|---|
| max_dlq_12m | 3.535 |
| n_dlq_12m | 3.466 |
| n_rollfwd_12m | 3.444 |
| max_dlq_ever | 3.404 |
| dlq_now | 3.310 |
| dlq_lag1 | 2.360 |
| n_60_12m | 2.210 |
| n_cure_12m | 1.678 |
| fico | 0.956 |
| upb_chg_6m | 0.795 |
