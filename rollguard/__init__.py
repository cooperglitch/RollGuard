"""RollGuard: early-warning delinquency forecasting on Freddie Mac loan-level data."""
import os

# SQLAlchemy's optional compiled extension is blocked by some Windows Application Control
# policies; the pure-Python implementation is functionally identical.
os.environ.setdefault("DISABLE_SQLALCHEMY_CEXT_RUNTIME", "1")
