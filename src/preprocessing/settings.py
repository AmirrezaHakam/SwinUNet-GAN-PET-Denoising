# config/settings.py

"""
Configuration settings for PET preprocessing pipeline.
"""

from pathlib import Path
from dataclasses import dataclass
import logging


@dataclass
class DataPaths:
    """Data directory paths."""

    raw_data_dir: Path
    output_base_dir: Path

    def __post_init__(self):
        """Convert strings to Path objects."""
        self.raw_data_dir = Path(self.raw_data_dir)
        self.output_base_dir = Path(self.output_base_dir)

        # Stage-specific directories
        self.stage01_output = self.output_base_dir / "stage01_dicom_to_nifti"
        self.stage02a_output = self.output_base_dir / "stage02a_resampling"
        self.logs_dir = self.output_base_dir / "logs"

    def create_directories(self):
        """Create all necessary directories."""
        for dir_path in [
            self.output_base_dir,
            self.stage01_output,
            self.stage02a_output,
            self.logs_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""

    # Parallel processing
    parallel_processing: bool = True
    n_workers: int = 4

    # General settings
    debug_mode: bool = False
    save_intermediate: bool = True
    compress_output: bool = True

    # Stage 01 specific
    dicom_recursive_search: bool = True
    max_search_depth: int = 5
    export_metadata: bool = True

    # Stage 02a specific
    target_spacing: tuple = (2.0, 2.0, 2.0)  # mm
    interpolation: str = "linear"


def setup_logging(
    log_level: str = "INFO", log_to_file: bool = True, log_dir: Path = None
) -> logging.Logger:
    """
    Setup logging configuration.

    Args:
        log_level: Logging level
        log_to_file: Save logs to file
        log_dir: Directory for log files

    Returns:
        Configured logger
    """
    logger = logging.getLogger("PET_Pipeline")
    logger.setLevel(getattr(logging, log_level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter("%(levelname)s - %(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    if log_to_file and log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"pipeline_{timestamp}.log"

        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

        logger.info(f"📝 Log file: {log_file}")

    return logger
