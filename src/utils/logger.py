"""
Logging utility for the preprocessing pipeline
"""

import logging
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str, log_dir: Path, level: int = logging.INFO, console: bool = True
) -> logging.Logger:
    """
    Creates a configured logger with file and optional console handlers.

    Args:
        name: Logger name (usually __name__ from calling module)
        log_dir: Directory to save log files
        level: Logging level (default: INFO)
        console: Whether to print logs to console (default: True)

    Returns:
        Configured logger instance
    """
    # Create log directory
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{name.replace('.', '_')}_{timestamp}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
