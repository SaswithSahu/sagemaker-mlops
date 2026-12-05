"""Logging setup — call configure() once at the entrypoint, get_logger() everywhere else.

Absolute imports mean `import logging` below is the stdlib module, not this file.
"""

import logging
import sys
from logging import Logger
from logging.handlers import RotatingFileHandler

from src.config import settings

_ROOT_NAME = "pipeline"
_configured = False


def configure(level: str | None = None, *, to_file: bool | None = None) -> Logger:
    """Attach handlers to the package root logger. Safe to call more than once."""
    global _configured

    cfg = settings.log
    root = logging.getLogger(_ROOT_NAME)

    if _configured:
        if level is not None:
            root.setLevel(level.upper())
        return root

    root.setLevel((level or cfg.level).upper())
    root.propagate = False          # don't double-log through the real root
    formatter = logging.Formatter(cfg.fmt)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if cfg.to_file if to_file is None else to_file:
        settings.paths.ensure()
        rotating = RotatingFileHandler(
            settings.paths.logs / cfg.filename,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        rotating.setFormatter(formatter)
        root.addHandler(rotating)

    _configured = True
    return root


def get_logger(name: str) -> Logger:
    """Return a logger under the package root, configuring on first use."""
    if not _configured:
        configure()

    # "src.pipeline.preprocessing" -> "pipeline.preprocessing"
    # "src.core.logging"            -> "pipeline.core.logging"
    stem = name[4:] if name.startswith("src.") else name
    if stem == _ROOT_NAME or stem.startswith(f"{_ROOT_NAME}."):
        return logging.getLogger(stem)
    return logging.getLogger(f"{_ROOT_NAME}.{stem}")
