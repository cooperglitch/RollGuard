"""LightGBM and XGBoost challengers, tuned with Optuna on the time-based validation split."""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lightgbm(Xtr, ytr, wtr, Xva, yva, n_trials: int, seed: int):
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr, free_raw_data=False)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary", "metric": "average_precision", "verbosity": -1,
            "seed": seed, "feature_pre_filter": False, "bagging_freq": 1,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 20.0, log=True),
        }
        m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        trial.set_user_attr("best_iter", m.best_iteration)
        return average_precision_score(yva, m.predict(Xva, num_iteration=m.best_iteration))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params, objective="binary", verbosity=-1, seed=seed,
                bagging_freq=1, feature_pre_filter=False)
    n_iter = max(50, study.best_trial.user_attrs["best_iter"])
    log.info("LightGBM best valid PR-AUC %.4f after %d trials (%d trees)",
             study.best_value, n_trials, n_iter)
    model = lgb.train(best, dtr, num_boost_round=n_iter)
    return model, study


def tune_xgboost(Xtr, ytr, wtr, Xva, yva, n_trials: int, seed: int):
    def make(trial_or_params):
        p = trial_or_params
        return xgb.XGBClassifier(
            n_estimators=2000, tree_method="hist", enable_categorical=True,
            eval_metric="aucpr", early_stopping_rounds=100, random_state=seed, n_jobs=-1,
            max_cat_to_onehot=1, **p)

    def objective(trial: optuna.Trial) -> float:
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 20.0, log=True),
        }
        m = make(p).fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], verbose=False)
        trial.set_user_attr("best_iter", m.best_iteration)
        return average_precision_score(yva, m.predict_proba(Xva)[:, 1])

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("XGBoost best valid PR-AUC %.4f after %d trials", study.best_value, n_trials)
    model = make(study.best_params).fit(Xtr, ytr, sample_weight=wtr,
                                        eval_set=[(Xva, yva)], verbose=False)
    return model, study


def lgb_contributions(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Exact TreeSHAP values (log-odds space) from LightGBM; last column is the bias."""
    return model.predict(X, pred_contrib=True)
