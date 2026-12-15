"""Shared fixtures: a small synthetic dataset loaded into a throwaway SQLite database."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

from rollguard.config import Config
from rollguard.ingest import get_engine, ingest

ROOT = Path(__file__).resolve().parent.parent
LOANS_PER_YEAR = 300


def _load_make_synthetic():
    spec = importlib.util.spec_from_file_location("make_synthetic",
                                                  ROOT / "scripts" / "make_synthetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make


def _cfg(base: Path, db: Path) -> Config:
    cfg = Config()
    cfg.raw_dir = base / "raw"
    cfg.work_dir = base / "work"
    cfg.report_dir = base / "reports"
    cfg.db_url = f"sqlite:///{db.as_posix()}"
    cfg.ensure_dirs()
    return cfg


@pytest.fixture(scope="session")
def synthetic_db(tmp_path_factory) -> Path:
    """Generate synthetic Freddie Mac-format files once and ingest them into SQLite."""
    base = tmp_path_factory.mktemp("rollguard")
    raw = base / "raw"
    raw.mkdir()
    _load_make_synthetic()(raw, LOANS_PER_YEAR, 2014, 2021, 202312, seed=11)
    db = base / "pristine.db"
    ingest(_cfg(base, db))
    get_engine(_cfg(base, db)).dispose()
    return db


@pytest.fixture
def cfg(synthetic_db, tmp_path) -> Config:
    """A Config pointing at a private copy of the database, so a test may modify it."""
    db = tmp_path / "test.db"
    shutil.copy(synthetic_db, db)
    (tmp_path / "raw").mkdir()
    return _cfg(tmp_path, db)
