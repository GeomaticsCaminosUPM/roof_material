"""Logging helpers shared by every pipeline step."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_FILENAME = "execution.log"


def configure_logging(
    output_directory: str | Path, level: int = logging.INFO
) -> Path:
    """Configure root logging to console and to ``execution.log``.

    Args:
        output_directory: Directory where the log file is written.
        level: Logging level for both handlers.

    Returns:
        Path of the log file.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / LOG_FILENAME

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(LOG_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return log_file


def get_logger(name: str) -> logging.Logger:
    """Return a module level logger.

    Args:
        name: Usually ``__name__``.

    Returns:
        The logger instance.
    """
    return logging.getLogger(name)


@contextmanager
def log_step(logger: logging.Logger, description: str) -> Iterator[None]:
    """Log the start, end and duration of a processing step.

    Args:
        logger: Logger to write to.
        description: Human readable step description.

    Yields:
        None.
    """
    logger.info("START %s", description)
    started = time.perf_counter()
    try:
        yield
    except Exception:
        logger.exception("FAILED %s", description)
        raise
    elapsed = time.perf_counter() - started
    logger.info("DONE  %s (%.2f s)", description, elapsed)
