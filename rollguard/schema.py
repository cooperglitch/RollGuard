"""Column layouts of the Freddie Mac Single-Family Loan-Level Dataset (sample files).

Files are pipe-delimited with no header:
  sample_orig_YYYY.txt  - one row per loan (origination attributes)
  sample_perf_YYYY.txt  - one row per loan per month (monthly performance;
                          named sample_svcg_YYYY.txt in releases before 2026)

Layouts follow Freddie Mac's July 2026 file layout (file_layout_july_2026.xlsx and
file_headers_july_2026.zip on the dataset page). Compared with earlier releases, the
origination file dropped SERVICER NAME and MI CANCELLATION INDICATOR (both moved to the
performance file) and gained VANTAGESCORE 4.0. Every column RollGuard uses keeps its
position. The loader warns if a file has a column count it does not expect.
"""

ORIG_COLS = [
    "fico", "first_pay_date", "fthb_flag", "maturity_date", "msa", "mi_pct",
    "n_units", "occupancy", "orig_cltv", "orig_dti", "orig_upb", "orig_ltv",
    "orig_rate", "channel", "ppm_flag", "amort_type", "state", "prop_type",
    "postal_code", "loan_id", "purpose", "orig_term", "n_borrowers", "seller",
    "super_conforming", "pre_harp_id", "program_ind", "harp_ind",
    "valuation_method", "io_ind", "vantage_score",
]

SVCG_COLS = [
    "loan_id", "period", "cur_upb", "dlq_status", "loan_age", "rem_months",
    "defect_settle_date", "mod_flag", "zb_code", "zb_date", "cur_rate",
    "cur_nonint_upb", "ddlpi", "mi_recov", "net_sale_proceeds", "non_mi_recov",
    "total_expenses", "legal_costs", "maint_costs", "taxes_ins", "misc_expenses",
    "actual_loss", "cum_mod_cost", "step_mod_flag", "payment_deferral", "eltv",
    "zb_removal_upb", "dlq_accrued_int", "dlq_disaster", "assist_status",
    "cur_month_mod_cost", "int_bearing_upb", "mi_cancel_ind", "servicer",
    "bankruptcy_cramdown_costs",
]

ORIG_KEEP = [
    "loan_id", "fico", "first_pay_date", "fthb_flag", "mi_pct", "n_units", "occupancy",
    "orig_cltv", "orig_dti", "orig_upb", "orig_ltv", "orig_rate", "channel", "state",
    "prop_type", "purpose", "orig_term", "n_borrowers",
]

SVCG_KEEP = [
    "loan_id", "period", "cur_upb", "dlq_status", "loan_age", "rem_months", "mod_flag",
    "zb_code", "cur_rate", "step_mod_flag", "payment_deferral", "eltv", "dlq_disaster",
    "assist_status",
]

# Static (origination) features used by the models.
STATIC_NUM = ["fico", "orig_dti", "orig_ltv", "orig_cltv", "orig_rate", "orig_upb",
              "orig_term", "mi_pct", "n_borrowers", "n_units", "fthb"]
STATIC_CAT = ["occupancy", "channel", "prop_type", "purpose", "state"]

# Behavioural features produced by sql/snapshot_features.sql (point-in-time).
BEHAV_NUM = [
    "dlq_now", "dlq_lag1", "max_dlq_12m", "max_dlq_ever", "n_dlq_12m", "n_60_12m",
    "n_rollfwd_12m", "n_cure_12m", "n_forb_12m", "n_assist_12m", "forb_now",
    "assist_now", "disaster_now", "ever_mod", "deferral_now", "loan_age",
    "rem_months", "eltv", "upb_ratio", "upb_chg_6m", "rate_delta", "n_obs_12m",
    "state_dlq30_rate", "state_forb_rate",
]

NUM_FEATURES = STATIC_NUM + BEHAV_NUM
CAT_FEATURES = STATIC_CAT
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# Plain-English descriptions used for SHAP reason codes.
FEATURE_DESC = {
    "fico": "credit score at origination", "orig_dti": "debt-to-income ratio",
    "orig_ltv": "loan-to-value at origination", "orig_cltv": "combined LTV",
    "orig_rate": "note rate", "orig_upb": "original loan amount", "orig_term": "loan term",
    "mi_pct": "mortgage-insurance coverage", "n_borrowers": "number of borrowers",
    "n_units": "number of units", "fthb": "first-time homebuyer",
    "occupancy": "occupancy type", "channel": "origination channel",
    "prop_type": "property type", "purpose": "loan purpose", "state": "property state",
    "dlq_now": "currently delinquent", "dlq_lag1": "delinquent last month",
    "max_dlq_12m": "worst delinquency in last 12 months",
    "max_dlq_ever": "worst delinquency since origination",
    "n_dlq_12m": "months delinquent in last 12", "n_60_12m": "months 60+ DPD in last 12",
    "n_rollfwd_12m": "roll-forwards in last 12 months", "n_cure_12m": "cures in last 12 months",
    "n_forb_12m": "months in forbearance (last 12)", "n_assist_12m": "months on assistance (last 12)",
    "forb_now": "currently in forbearance", "assist_now": "currently on an assistance plan",
    "disaster_now": "disaster-related delinquency flag", "ever_mod": "loan has been modified",
    "deferral_now": "payment deferral", "loan_age": "loan age", "rem_months": "months to maturity",
    "eltv": "current estimated LTV", "upb_ratio": "share of balance still outstanding",
    "upb_chg_6m": "balance paydown over 6 months", "rate_delta": "rate change since origination",
    "n_obs_12m": "months of history", "state_dlq30_rate": "state 30+ DPD rate this month",
    "state_forb_rate": "state forbearance rate this month",
}
