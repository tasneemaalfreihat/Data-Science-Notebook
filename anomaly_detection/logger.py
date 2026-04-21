"""Centralized logging configuration.

The rest of the project imports :func:`get_logger` and never calls
``logging.basicConfig`` directly. All logs go to both stdout and a
rotating log file whose location is defined in :file:`config.yaml`.
"""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def _ensure_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)


def configure_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_bytes: int = 10_485_760,
    backup_count: int = 5,
) -> None:
    """Initialize the root logger. Idempotent."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file:
        _ensure_dir(log_file)
        rotating = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        rotating.setFormatter(formatter)
        root.addHandler(rotating)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, configuring the root once lazily."""
    if not _CONFIGURED:
        try:
            from config_loader import load_config
            cfg = load_config()
            configure_logging(
                level=cfg.logging.level,
                log_file=cfg.logging.log_file,
                max_bytes=cfg.logging.max_bytes,
                backup_count=cfg.logging.backup_count,
            )
        except Exception:
            # Fall back to a minimal console-only configuration if config fails.
            configure_logging()
    return logging.getLogger(name)
