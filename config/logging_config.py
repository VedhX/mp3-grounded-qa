"""
Standardized Logging Configuration.
Sets up one consistent log format for the whole RAG pipeline. Logs go to stderr so that the
program's real output on stdout (answers, validation results) stays clean when piped or saved.

Functions:
- setup_logger(name): Returns a pre-configured Python logger instance.
"""

import logging
import sys


def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s - %(name)s - %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger
