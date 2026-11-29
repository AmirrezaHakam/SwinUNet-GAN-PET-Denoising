"""Entry point for the Phase 1 PET preprocessing pipeline (Stages 01-08)."""

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    DicomConverter,
    Stage02_Resampling,
    Stage03_SpatialNormalizer,
    Stage04_SkullStripper,
    Stage05_IntensityNormalizer,
    Stage06_NoiseSimulation,
    Stage07_DataSplitting,
    Stage08_SliceExtraction,
)


def main() -> None:
    """Parse CLI arguments and invoke the requested Phase 1 preprocessing stage."""
    parser = argparse.ArgumentParser(description="Run Phase 1 PET preprocessing stages")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/phase1_preprocessing.yaml",
        help="Path to Phase 1 preprocessing YAML configuration",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="07",
        choices=["01", "02", "03", "04", "05", "06", "07", "08"],
        help="Stage number to verify/run (01-08)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Override processed output base directory",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    proc_cfg = cfg["processing"]
    base_dir = args.base_dir or Path(paths_cfg["output_base_dir"])

    if args.stage == "01":
        DicomConverter(output_dir=base_dir / "stage01_dicom_to_nifti")
    elif args.stage == "02":
        Stage02_Resampling(base_dir=base_dir)
    elif args.stage == "03":
        Stage03_SpatialNormalizer(output_dir=base_dir / "stage03_spatial_norm")
    elif args.stage == "04":
        Stage04_SkullStripper(
            input_dir=base_dir / "stage03_spatial_norm",
            output_dir=base_dir / "stage04_skull_stripped",
        )
    elif args.stage == "05":
        Stage05_IntensityNormalizer(
            input_dir=base_dir / "stage04_skull_stripped",
            output_dir=base_dir / "stage05_intensity_normalized",
        )
    elif args.stage == "06":
        Stage06_NoiseSimulation(
            input_dir=base_dir / "stage05_intensity_normalized",
            output_dir=base_dir / "stage06_simulated_noise",
            random_seed=proc_cfg.get("seed", 42),
        )
    elif args.stage == "07":
        Stage07_DataSplitting(
            base_dir=base_dir,
            train_ratio=proc_cfg.get("train_ratio", 0.80),
            val_ratio=proc_cfg.get("val_ratio", 0.10),
            test_ratio=proc_cfg.get("test_ratio", 0.10),
            random_seed=proc_cfg.get("seed", 42),
        ).run()
    elif args.stage == "08":
        Stage08_SliceExtraction(
            base_dir=base_dir,
            split_dir=base_dir / "stage07_dataset_splits",
            output_dir=base_dir / "stage08_slice_extraction/slices",
        ).execute()


if __name__ == "__main__":
    main()
