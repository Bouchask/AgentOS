"""Application logging configuration isolated from the standard-library module name."""
from __future__ import annotations
import logging
from utils.logger import configure_logger
def configure_application_logger(level: str) -> logging.Logger:
    """Configure and return the backend's structured root application logger."""
    return configure_logger("backend", level, json_output=True)
