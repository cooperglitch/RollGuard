"""RollGuard end-to-end pipeline.

    python run_pipeline.py                         # all steps on data/raw (Freddie Mac files)
    python run_pipeline.py --steps train,report    # re-run later steps only
    python run_pipeline.py --raw-dir data/synthetic --db sqlite:///data/synthetic.db --fast
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from rollguard.config import Config

STEPS = ["ingest", "quality", "features", "train", "report"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list of {STEPS}")
    ap.add_argument("--raw-dir", type=Path, help="folder with sample_orig_*.txt / sample_perf_*.txt")
    ap.add_argument("--db", help="SQLAlchemy URL, e.g. mysql+pymysql://user:pw@localhost/rollguard")
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--report-dir", type=Path)
    ap.add_argument("--loan-fraction", type=float, help="keep this share of loans at ingest")
    ap.add_argument("--target", choices=["y_true", "y_90"])
    ap.add_argument("--fast", action="store_true", help="few tuning trials / epochs (smoke test)")
    ap.add_argument("--allow-dq-errors", action="store_true",
                    help="report data-quality errors instead of stopping the pipeline")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = Config()
    if args.raw_dir:
        cfg.raw_dir = args.raw_dir.resolve()
    if args.db:
        cfg.db_url = args.db
    if args.work_dir:
        cfg.work_dir = args.work_dir.resolve()
    if args.report_dir:
        cfg.report_dir = args.report_dir.resolve()
    if args.loan_fraction:
        cfg.loan_fraction = args.loan_fraction
    if args.target:
        cfg.target = args.target
    if args.fast:
        cfg.lgb_trials, cfg.xgb_trials, cfg.gru_epochs = 8, 4, 4
    cfg.ensure_dirs()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    t0 = time.time()
    if "ingest" in steps:
        from rollguard.ingest import ingest
        ingest(cfg)
        for stale in ("panel.parquet",):        # cached panel depends on the DB contents
            (cfg.work_dir / stale).unlink(missing_ok=True)
    if "quality" in steps:
        from rollguard.quality import check_data
        check_data(cfg, raise_on_error=not args.allow_dq_errors)
    if "features" in steps:
        from rollguard.features import build_snapshots
        build_snapshots(cfg)
        (cfg.work_dir / "panel.parquet").unlink(missing_ok=True)
    if "train" in steps:
        from rollguard.train import train_all
        train_all(cfg)
    if "report" in steps:
        from rollguard.report import build_report
        build_report(cfg)
    logging.info("Finished %s in %.1f min", steps, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
