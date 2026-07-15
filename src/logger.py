"""Centralized logging utilities for the Legal Contract Analyzer.

Provides a single ``get_logger`` factory that every module in the project
uses to obtain a correctly configured logger: timestamped console output
plus a rotating log file under ``logs/pipeline.log``. Configuring logging
in one place avoids duplicate handlers, inconsistent formats, and
accidental log-spam when modules are imported multiple times.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from config.config import CONFIG

# Guards against attaching duplicate handlers if get_logger() is called
# multiple times for the same logger name (e.g. across repeated imports
# during interactive use or testing).
_CONFIGURED_LOGGERS: set[str] = set()


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Create or retrieve a configured logger.

    Args:
        name: Logger name, conventionally the calling module's
            ``__name__`` (e.g. ``"src.pdf_extractor"``).
        log_file: Optional override for the log file path. Defaults to
            ``CONFIG.paths.log_file`` (``logs/pipeline.log``).

    Returns:
        logging.Logger: A logger with both a console (stdout) handler and
        a rotating file handler attached, using the format and level
        defined in ``config.config.LoggingConfig``. Safe to call multiple
        times for the same ``name`` — handlers are only attached once.
    """
    logger = logging.getLogger(name)

    if name in _CONFIGURED_LOGGERS:
        return logger

    level = getattr(logging, CONFIG.logging.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt=CONFIG.logging.log_format,
        datefmt=CONFIG.logging.date_format,
    )

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    resolved_log_file = log_file if log_file is not None else CONFIG.paths.log_file
    resolved_log_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        filename=str(resolved_log_file),
        maxBytes=CONFIG.logging.max_bytes,
        backupCount=CONFIG.logging.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    _CONFIGURED_LOGGERS.add(name)
    return logger


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.logger` from project root
    test_logger = get_logger(__name__)
    test_logger.debug("This is a DEBUG message (may be filtered by level).")
    test_logger.info("Logger initialized successfully.")
    test_logger.warning("This is a WARNING-level test message.")
    test_logger.error("This is an ERROR-level test message.")
    print(f"Log file written to: {CONFIG.paths.log_file}")
