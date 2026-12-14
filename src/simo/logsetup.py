"""Centralized logging configuration for SIMO CLI entry point.

Only used by CLI; library users configure their own logging.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

_TEXT_FMT = (
    "ts=%(asctime)s level=%(levelname)s component=%(name)s "
    "func=%(funcName)s:%(lineno)d event=%(message)s"
)
_TEXT_DATEFMT = "%Y-%m-%d %H:%M:%S"

_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

_CONFIGURED = False  # idempotency guard


def configure_logging(level: str = "INFO", to_file: bool = False, file_path: Optional[str] = None) -> None:
    """
    Configure logging for SIMO CLI.

    This function is intended for use by SIMO's CLI entry point only.
    Library users should configure their own logging via standard Python
    logging (e.g., logging.basicConfig() or custom handlers).

    This function:
    - Sets the root logger level
    - Adds a console handler with structured format
    - Optionally adds a file handler

    Note: This function does NOT clear existing handlers to avoid
    interfering with application logging when SIMO is used as a library.

    Call this ONCE at program startup (e.g., cli/main).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    lvl = _LEVELS.get(level.upper(), logging.INFO)
    fmt = logging.Formatter(fmt=_TEXT_FMT, datefmt=_TEXT_DATEFMT)

    root = logging.getLogger()
    root.setLevel(lvl)

    # Add console handler if none exists (avoid duplicates from basicConfig)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)

    if to_file and file_path:
        try:
            # Ensure log directory exists
            log_path = Path(file_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(file_path, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except Exception as exc:
            # keep running; warn once to console
            root.warning("log_file_attach_failed path=%s err=%r", file_path, exc)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Convenience accessor if you prefer, but modules can just call logging.getLogger(__name__)."""
    return logging.getLogger(name)