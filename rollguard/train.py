"""Train every model on the training window and score all evaluation splits."""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from .config import Config
from .features import add_months, build_panel, cut_sequences, load_snapshots, panel_matrix
from .gbm import tune_lightgbm, tune_xgboost
from .ingest import get_engine
from .markov import MarkovRollRate
from .metrics import Platt, logit
from .schema import ALL_FEATURES, CAT_FEATURES, NUM_FEATURES
from .scorecard import WoEScorecard
from .seq_model import StaticPrep, predict_gru, train_gru

log = logging.getLogger(__name__)
MODELS = ["markov", "scorecard", "xgboost", "lightgbm", "gru", "hybrid"]
TRAIN_REF_MAX = 200_000   # rows of the full train split scored for PSI reference


def _timer(name):
    t0 = time.time()
    return lambda: log.info("%s done in %.0fs", name, time.time() - t0)


def train_all(cfg: Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    df = load_snapshots(cfg)
    tgt = cfg.target

    # ---- training sample with negative down-sampling (weights keep PDs unbiased)
    full_tr = df[df["split"] == "train"]
    keep = (full_tr[tgt] == 1) | (rng.random(len(full_tr)) < cfg.train_neg_rate)
    tr = full_tr[keep].reset_index(drop=True)
    w_tr = np.where(tr[tgt] == 1, 1.0, 1.0 / cfg.train_neg_rate)
    va = df[df["split"] == "valid"].reset_index(drop=True)
    ref = full_tr.sample(min(TRAIN_REF_MAX, len(full_tr)), random_state=cfg.seed)
    ev = pd.concat([ref, df[df["split"] != "train"]], ignore_index=True)
    y_tr, y_va = tr[tgt].to_numpy(), va[tgt].to_numpy()
    log.info("Train sample %d rows (bad rate %.3f%% unweighted) | valid %d | eval %d",
             len(tr), 100 * y_tr.mean(), len(va), len(ev))
    if y_tr.sum() < 20 or y_va.sum() < 5:
        raise RuntimeError("Too few positives to train; widen splits or add vintages.")

    raw_va, raw_ev = {}, {}
    out_dir = cfg.work_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Markov roll-rate baseline
    done = _timer("Markov roll-rate")
    engine = get_engine(cfg)
    tr_start, tr_end = cfg.splits["train"]
    mk = MarkovRollRate(cfg.horizon).fit(engine, tr_start, add_months(tr_end, cfg.horizon - 1))
    raw_va["markov"], raw_ev["markov"] = mk.predict(va), mk.predict(ev)
    json.dump({k: v.round(5).tolist() for k, v in mk.P.items()},
              open(out_dir / "markov_transition_matrices.json", "w"), indent=1)
    done()

    # ---- 2. WoE logistic scorecard
    done = _timer("WoE scorecard")
    sc = WoEScorecard(NUM_FEATURES, CAT_FEATURES).fit(tr, y_tr, w_tr)
    raw_va["scorecard"], raw_ev["scorecard"] = sc.predict_proba(va), sc.predict_proba(ev)
    sc.iv.rename("information_value").to_csv(out_dir / "scorecard_iv.csv")
    sc.points_table().to_csv(out_dir / "scorecard_points.csv", index=False)
    done()

    # ---- 3/4. Gradient boosting challengers
    Xtr, Xva, Xev = tr[ALL_FEATURES], va[ALL_FEATURES], ev[ALL_FEATURES]
    done = _timer("XGBoost")
    xm, _ = tune_xgboost(Xtr, y_tr, w_tr, Xva, y_va, cfg.xgb_trials, cfg.seed)
    raw_va["xgboost"], raw_ev["xgboost"] = xm.predict_proba(Xva)[:, 1], xm.predict_proba(Xev)[:, 1]
    xm.save_model(out_dir / "xgboost.json")
    done()

    done = _timer("LightGBM")
    lm, study = tune_lightgbm(Xtr, y_tr, w_tr, Xva, y_va, cfg.lgb_trials, cfg.seed)
    raw_va["lightgbm"], raw_ev["lightgbm"] = lm.predict(Xva), lm.predict(Xev)
    lm.save_model(str(out_dir / "lightgbm.txt"))
    json.dump(study.best_params, open(out_dir / "lightgbm_best_params.json", "w"), indent=1)
    done()

    # ---- 5. GRU on 12-month payment sequences
    done = _timer("GRU")
    panel = build_panel(cfg, end=int(ev["period"].max()))
    pmat = panel_matrix(panel)
    seq = lambda d: cut_sequences(panel, pmat, d, cfg.seq_len)
    sp = StaticPrep(NUM_FEATURES).fit(tr)
    gru = train_gru(seq(tr), sp.transform(tr), y_tr, w_tr, seq(va), sp.transform(va), y_va,
                    hidden=cfg.gru_hidden, epochs=cfg.gru_epochs, batch=cfg.gru_batch,
                    seed=cfg.seed)
    raw_va["gru"] = predict_gru(gru, seq(va), sp.transform(va))
    raw_ev["gru"] = np.concatenate([predict_gru(gru, seq(ev.iloc[i:i + 200_000]),
                                                sp.transform(ev.iloc[i:i + 200_000]))
                                    for i in range(0, len(ev), 200_000)])
    torch.save(gru.state_dict(), out_dir / "gru.pt")
    del panel, pmat
    done()

    # ---- 6. Hybrid: log-odds blend of LightGBM and GRU, weight picked on validation
    best_w, best_ap = 1.0, -1.0
    for w in np.linspace(0, 1, 11):
        ap = average_precision_score(
            y_va, w * logit(raw_va["lightgbm"]) + (1 - w) * logit(raw_va["gru"]))
        if ap > best_ap:
            best_w, best_ap = w, ap
    log.info("Hybrid weight on LightGBM = %.1f (valid PR-AUC %.4f)", best_w, best_ap)
    sig = lambda z: 1 / (1 + np.exp(-z))
    for raw in (raw_va, raw_ev):
        raw["hybrid"] = sig(best_w * logit(raw["lightgbm"]) + (1 - best_w) * logit(raw["gru"]))

    # ---- calibrate every model on validation (Platt), score the evaluation set
    keep_cols = ["loan_key", "period", "split", "y_90", "y_true", "forb_in_window",
                 "dlq_now", "fico", "state"]
    preds = ev[keep_cols].copy()
    for m in MODELS:
        cal = Platt().fit(raw_va[m], y_va)
        preds[f"raw_{m}"] = raw_ev[m].astype(np.float32)
        preds[f"p_{m}"] = cal(raw_ev[m]).astype(np.float32)
    preds.to_parquet(cfg.work_dir / "predictions.parquet", index=False)
    json.dump({"hybrid_weight_lightgbm": best_w, "target": tgt, "train_rows": int(len(tr)),
               "train_neg_rate": cfg.train_neg_rate},
              open(out_dir / "training_meta.json", "w"), indent=1)
    return preds
