"""Frontend logging: mirrors warnings into the API's log directory.

Modules only call `logging.getLogger`; handlers are attached here.
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging() -> None:
    """Send the API client's warnings to frontend.log, next to the API's own logs.
    Safe to call on every Streamlit rerun."""
    logger = logging.getLogger("api")
    if any(getattr(h, "_frontend_file", False) for h in logger.handlers):
        return
    folder = "testing" if os.environ.get("APP_ENV") == "test" else "app"
    path = Path(__file__).resolve().parents[1] / "backend" / "logs" / folder
    try:
        path.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path / "frontend.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    except OSError:
        return  # a read-only mount must not take the dashboard down
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler._frontend_file = True
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
