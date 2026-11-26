"""Evaluation, COVID stress test, SHAP explainability and the markdown report."""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .config import Config  # noqa: E402
from .features import load_snapshots  # noqa: E402
from .gbm import lgb_contributions  # noqa: E402
from .markov import STATE_NAMES  # noqa: E402
from .metrics import Platt, confusion_at_top, evaluate, psi  # noqa: E402
from .schema import ALL_FEATURES, FEATURE_DESC, NUM_FEATURES  # noqa: E402
from .train import MODELS  # noqa: E402

log = logging.getLogger(__name__)

LABELS = {"markov": "Markov roll-rate", "scorecard": "WoE logistic scorecard",
          "xgboost": "XGBoost", "lightgbm": "LightGBM", "gru": "GRU (sequences)",
          "hybrid": "Hybrid LightGBM+GRU"}
# Fixed categorical order (validated default palette), plus dash patterns as a
# second encoding so identity never depends on colour alone.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
DASHES = [(0, (1, 1.5)), (0, (4, 2)), (0, (6, 2, 1, 2)), "-", (0, (2, 1)), "-"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                 for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures
def fig_pr_curves(preds, split, target, path, title):
    sub = preds[preds["split"] == split]
    y = sub[target].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for i, m in enumerate(MODELS):
        p, r, _ = precision_recall_curve(y, sub[f"p_{m}"])
        ax.plot(r, p, color=COLORS[i], linestyle=DASHES[i], linewidth=2,
                label=f"{LABELS[m]}")
    ax.axhline(y.mean(), color=INK2, linewidth=1, linestyle=":")
    ax.text(0.99, y.mean(), " base rate", color=INK2, fontsize=8, va="bottom", ha="right")
    _style(ax, title, "Recall", "Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_calibration(y, p_before, p_after, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    for p, lab, c, ls in [(p_before, "Calibrated pre-COVID", COLORS[1], (0, (4, 2))),
                          (p_after, "Re-calibrated on 2020 data", COLORS[0], "-")]:
        order = np.argsort(p)
        bins = np.array_split(order, 10)
        xs = [p[b].mean() for b in bins]
        ys = [y[b].mean() for b in bins]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=lab)
    hi = max(np.max(p_before), np.max(p_after), 1e-3)
    lim = min(1.0, float(np.quantile(np.concatenate([p_before, p_after]), 0.999)) * 1.1 + 1e-3)
    lim = min(lim, hi)
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle=":", label="Perfect calibration")
    _style(ax, title, "Predicted PD (decile mean)", "Observed default rate")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_bar(values: pd.Series, path, title, xlabel, color=COLORS[0], ref_lines=()):
    values = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(values) + 1.2), dpi=150)
    ax.barh(range(len(values)), values.to_numpy(), color=color, height=0.7)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(values.index, fontsize=8, color=INK)
    for x, _ in ref_lines:
        ax.axvline(x, color=INK2, linestyle=":", linewidth=1)
    if ref_lines:
        xlabel += "\n(dotted lines: " + ", ".join(f"{x:g} {lab}" for x, lab in ref_lines) + ")"
    _style(ax, "", xlabel, "")
    ax.grid(axis="y", visible=False)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roll_matrix(P: np.ndarray, path, title):
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=150)
    # Sequential single-hue ramp (light -> dark blue) on a log-ish scale.
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#9dc8f7", "#257de0", "#0e3d7e"])
    M = P[:3]
    ax.imshow(np.clip(M, 1e-4, 1), cmap=cmap, norm=LogNorm(1e-4, 1), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{100 * v:.2f}%", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.05 else INK)
    ax.set_xticks(range(5))
    ax.set_xticklabels(STATE_NAMES, fontsize=8, color=INK)
    ax.set_yticks(range(3))
    ax.set_yticklabels(STATE_NAMES[:3], fontsize=8, color=INK)
    ax.set_xlabel("Next month", color=INK2)
    ax.set_ylabel("This month", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- report
def build_report(cfg: Config) -> None:
    preds = pd.read_parquet(cfg.work_dir / "predictions.parquet")
    meta = json.load(open(cfg.work_dir / "models" / "training_meta.json"))
    tgt = cfg.target
    figs = cfg.fig_dir
    results: dict = {"target": tgt, "meta": meta}
    md = ["# RollGuard: results\n",
          f"Target: **{tgt}** = loan reaches 90+ DPD (or exits with a loss) within "
          f"{cfg.horizon} months"
          + (", excluding 90+ months reported under forbearance / disaster relief."
             if tgt == "y_true" else ".") + "\n",
          "All probabilities are Platt-calibrated on the validation split. "
          "Discrimination metrics (PR-AUC, Gini, KS) are unaffected by calibration.\n"]

    # ---- 1. model comparison per split
    rows = []
    for split in ("valid", "covid", "recovery"):
        sub = preds[preds["split"] == split]
        if sub.empty or sub[tgt].sum() == 0:
            continue
        for m in MODELS:
            r = evaluate(sub[tgt].to_numpy(), sub[f"p_{m}"].to_numpy())
            rows.append({"split": split, "model": LABELS[m], **r})
    perf = pd.DataFrame(rows)
    results["performance"] = rows
    show = ["split", "model", "n", "bad_rate", "pr_auc", "roc_auc", "gini", "ks",
            "recall@5%", "lift@10%", "brier", "ece"]
    md += ["## 1. Model comparison (out-of-time)\n", md_table(perf[show]), ""]
    for split, title in [("valid", "Validation (2018-19 snapshots)"),
                         ("covid", "COVID out-of-time (2020 snapshots)")]:
        if (preds["split"] == split).any() and preds.loc[preds["split"] == split, tgt].sum():
            fig_pr_curves(preds, split, tgt, figs / f"pr_curve_{split}.png",
                          f"Precision-recall: {title}")
            md.append(f"![PR curve {split}](figures/pr_curve_{split}.png)\n")

    v = perf[perf["split"] == "valid"].set_index("model")
    if len(v):
        base, best = v.loc[LABELS["scorecard"]], v.loc[LABELS["hybrid"]]
        md.append(f"**Headline:** on validation the hybrid model lifts PR-AUC from "
                  f"{base['pr_auc']:.3f} (WoE scorecard) to {best['pr_auc']:.3f}, Gini "
                  f"{base['gini']:.3f} to {best['gini']:.3f}, KS {base['ks']:.3f} to "
                  f"{best['ks']:.3f}.\n")
        sub = preds[preds["split"] == "valid"]
        cm, thr = confusion_at_top(sub[tgt].to_numpy(), sub["p_hybrid"].to_numpy(), 0.05)
        md += ["Confusion matrix, hybrid model, flagging the riskiest 5% (validation, "
               f"PD threshold {thr:.4f}):\n",
               md_table(pd.DataFrame(cm, index=["actual good", "actual bad"],
                                     columns=["predicted good", "predicted bad"])
                        .reset_index().rename(columns={"index": ""})), ""]

    # ---- 2. COVID stress test: forbearance vs true default
    cov = preds[preds["split"] == "covid"]
    md.append("## 2. COVID stress test\n")
    if len(cov):
        n90, ntrue = int(cov["y_90"].sum()), int(cov["y_true"].sum())
        forb_share = 1 - ntrue / max(n90, 1)
        results["covid_forbearance_share_of_90dpd"] = forb_share
        md.append(f"* In 2020 snapshots, {n90:,} loans reached 90+ DPD within {cfg.horizon} "
                  f"months but only {ntrue:,} were true defaults: **{100 * forb_share:.1f}%** "
                  "of 90+ DPD flags were forbearance-driven (payment pauses, not credit losses).")
        r90 = evaluate(cov["y_90"].to_numpy(), cov["p_hybrid"].to_numpy())
        rtr = evaluate(cov["y_true"].to_numpy(), cov["p_hybrid"].to_numpy())
        md.append(f"* Hybrid PR-AUC against the raw 90+ DPD label: {r90['pr_auc']:.3f}; against "
                  f"true default: {rtr['pr_auc']:.3f}. Raw 90+ DPD in 2020 is dominated by "
                  "forbearance that is already visible in the features (`forb_now`), so scoring "
                  "well on it measures the relief programme, not credit risk. That is why the model "
                  "is trained and judged on `y_true`.")
        f = cov[cov["forb_in_window"] == 1]
        if len(f) and f["y_90"].sum():
            md.append(f"* Among 2020 loans entering forbearance in the window, "
                      f"{100 * f['y_90'].mean():.1f}% hit 90+ DPD but only "
                      f"{100 * f['y_true'].mean():.1f}% truly defaulted.")
        results["covid_hybrid_y90"], results["covid_hybrid_ytrue"] = r90, rtr

    # PSI: score + features
    tr_ref = preds[preds["split"] == "train"]
    snaps = load_snapshots(cfg)
    psi_rows = []
    for split in ("valid", "covid", "recovery"):
        sub = preds[preds["split"] == split]
        if len(sub):
            psi_rows.append({"split": split,
                             "score_psi_hybrid": psi(tr_ref["p_hybrid"], sub["p_hybrid"]),
                             "score_psi_lightgbm": psi(tr_ref["p_lightgbm"], sub["p_lightgbm"])})
    if psi_rows:
        psi_df = pd.DataFrame(psi_rows)
        results["score_psi"] = psi_rows
        md += ["\nScore stability vs training population (PSI < 0.10 stable, 0.10-0.25 "
               "monitor, > 0.25 significant shift):\n", md_table(psi_df), ""]
    s_tr = snaps[snaps["split"] == "train"]
    s_cov = snaps[snaps["split"] == "covid"]
    if len(s_cov):
        fpsi = pd.Series({f: psi(s_tr[f].to_numpy(dtype=float), s_cov[f].to_numpy(dtype=float))
                          for f in NUM_FEATURES}).dropna().sort_values(ascending=False).head(12)
        results["feature_psi_covid"] = fpsi.round(4).to_dict()
        fig_bar(fpsi, figs / "feature_psi_covid.png", "Feature drift: train vs 2020 (PSI)",
                "Population Stability Index", color=COLORS[1],
                ref_lines=[(0.10, "monitor"), (0.25, "shift")])
        md.append("![Feature PSI](figures/feature_psi_covid.png)\n")

    # Recalibration: fit on 2020 H1, apply to 2021 H1
    a, b = cfg.recal_window
    cal_set = cov[cov["period"].between(a, b)]
    rec = preds[preds["split"] == "recovery"]
    if len(cal_set) and cal_set[tgt].sum() > 0 and len(rec) and rec[tgt].sum() > 0:
        recal = Platt().fit(cal_set["p_hybrid"].to_numpy(), cal_set[tgt].to_numpy())
        y = rec[tgt].to_numpy()
        p0 = rec["p_hybrid"].to_numpy()
        p1 = recal(p0)
        e0, e1 = evaluate(y, p0), evaluate(y, p1)
        results["recalibration"] = {"before": e0, "after": e1}
        verdict = ("improved" if e1["ece"] < e0["ece"] else "did **not** improve")
        md += [f"\nRe-calibration (Platt re-fit on {a}-{b} snapshots, the latest window whose "
               f"outcomes are fully known before 2021, evaluated on 2021 H1). Calibration "
               f"{verdict}: ECE {e0['ece']:.5f} → {e1['ece']:.5f}, mean PD "
               f"{e0['mean_pd']:.4f} → {e1['mean_pd']:.4f} vs observed {e0['bad_rate']:.4f}.\n",
               md_table(pd.DataFrame([
                   {"version": "pre-COVID calibration", "observed_rate": e0["bad_rate"],
                    "mean_pd": e0["mean_pd"], "brier": e0["brier"], "ece": e0["ece"]},
                   {"version": "re-calibrated", "observed_rate": e1["bad_rate"],
                    "mean_pd": e1["mean_pd"], "brier": e1["brier"], "ece": e1["ece"]}]),
                   floatfmt="{:.5f}"), ""]
        fig_calibration(y, p0, p1, figs / "recalibration_2021.png",
                        "Calibration on 2021 H1 snapshots")
        md.append("![Recalibration](figures/recalibration_2021.png)\n")

    # ---- 3. Markov roll rates
    mats = json.load(open(cfg.work_dir / "models" / "markov_transition_matrices.json"))
    fig_roll_matrix(np.array(mats["_all"]), figs / "roll_rate_matrix.png",
                    "Monthly roll-rate matrix (training window)")
    md += ["## 3. Roll-rate baseline\n", "![Roll rates](figures/roll_rate_matrix.png)\n"]

    # ---- 4. SHAP explainability + reason codes
    booster = lgb.Booster(model_file=str(cfg.work_dir / "models" / "lightgbm.txt"))
    snaps_cov = s_cov if len(s_cov) else snaps[snaps["split"] == "valid"]
    sample = snaps_cov.sample(min(20_000, len(snaps_cov)), random_state=cfg.seed)
    contrib = lgb_contributions(booster, sample[ALL_FEATURES])[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=ALL_FEATURES) \
        .sort_values(ascending=False).head(15)
    imp.index = [f"{f} ({FEATURE_DESC.get(f, f)})" for f in imp.index]
    results["shap_top_features"] = imp.round(5).to_dict()
    fig_bar(imp, figs / "shap_importance.png", "Top risk drivers (mean |SHAP|, LightGBM)",
            "Mean |SHAP value| (log-odds)")
    md += ["## 4. Explainability\n", "![SHAP](figures/shap_importance.png)\n"]
    try:
        import shap
        Xplot = sample[ALL_FEATURES].copy()
        for c in Xplot.select_dtypes("category"):
            Xplot[c] = Xplot[c].cat.codes
        shap.summary_plot(contrib, Xplot, show=False, max_display=15, plot_size=(7, 6))
        plt.title("SHAP summary (LightGBM)", loc="left", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(figs / "shap_beeswarm.png", dpi=150)
        plt.close("all")
        md.append("![SHAP beeswarm](figures/shap_beeswarm.png)\n")
    except Exception as e:  # plotting is optional
        log.warning("SHAP beeswarm skipped: %s", e)

    # Reason codes for the riskiest borrowers
    top = sample.assign(pd_lgb=booster.predict(sample[ALL_FEATURES])) \
        .sort_values("pd_lgb", ascending=False).head(200)
    tc = lgb_contributions(booster, top[ALL_FEATURES])[:, :-1]
    recs = []
    for i, (_, row) in enumerate(top.iterrows()):
        order = np.argsort(-tc[i])[:3]
        codes = [f"{ALL_FEATURES[j]}={row[ALL_FEATURES[j]]} ({FEATURE_DESC.get(ALL_FEATURES[j], '')})"
                 for j in order if tc[i, j] > 0]
        recs.append({"loan_key": row["loan_key"], "period": row["period"],
                     "raw_score": round(float(row["pd_lgb"]), 4),
                     "reason_1": codes[0] if len(codes) > 0 else "",
                     "reason_2": codes[1] if len(codes) > 1 else "",
                     "reason_3": codes[2] if len(codes) > 2 else ""})
    rc = pd.DataFrame(recs)
    rc.to_csv(cfg.report_dir / "reason_codes_top200.csv", index=False)
    md += ["Per-borrower reason codes (top 3 SHAP drivers) for the 200 riskiest accounts: "
           "`reports/reason_codes_top200.csv`. Example:\n",
           md_table(rc.head(5).drop(columns=["loan_key"])), ""]

    # ---- scorecard IV
    iv = pd.read_csv(cfg.work_dir / "models" / "scorecard_iv.csv", index_col=0).iloc[:, 0]
    md += ["## 5. Scorecard information value (top 10)\n",
           md_table(iv.head(10).rename("IV").reset_index().rename(columns={"index": "feature"})),
           ""]

    (cfg.report_dir / "results.md").write_text("\n".join(md), encoding="utf-8")
    json.dump(results, open(cfg.report_dir / "metrics.json", "w"), indent=1, default=float)
    log.info("Report written to %s", cfg.report_dir / "results.md")
