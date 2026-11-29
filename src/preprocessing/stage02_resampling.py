"""
Stage 02: Geometric Standardization (Resampling)
================================================

Purpose: Normalize heterogeneous PET images to a unified geometric space
- Isotropic 1.0mm resolution
- Fixed spatial dimensions (MNI152 standard)
- 4D temporal averaging
- Center of Mass alignment

Author: Senior Medical Imaging Engineer
Dataset: ADNI PET
Version: 2.0
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass
from tqdm import tqdm


class Stage02_Resampling:
    """
    Geometric standardization processor for PET neuroimaging.

    Features:
    - MNI152 space alignment (182, 218, 182)
    - Isotropic 1.0mm voxel spacing
    - 4D temporal averaging
    - Center of mass alignment
    - Comprehensive quality metrics
    """

    TARGET_SHAPE = (182, 218, 182)
    TARGET_SPACING = 1.0
    TARGET_AFFINE = np.array(
        [
            [-1.0, 0.0, 0.0, 90.0],
            [0.0, 1.0, 0.0, -126.0],
            [0.0, 0.0, 1.0, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    def __init__(self, base_dir: Path):
        """
        Initialize resampling processor.

        Args:
            base_dir: Base processing directory
        """
        self.base_dir = Path(base_dir)
        self.input_dir = self.base_dir / "stage01_dicom_to_nifti"
        self.output_dir = self.base_dir / "stage02_resampled"
        self.log_dir = self.base_dir.parent.parent / "logs"

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

        self.logger.info("=" * 80)
        self.logger.info("STAGE 02: GEOMETRIC STANDARDIZATION")
        self.logger.info("=" * 80)
        self.logger.info(f"Input:  {self.input_dir}")
        self.logger.info(f"Output: {self.output_dir}")
        self.logger.info(f"Target: {self.TARGET_SHAPE} @ {self.TARGET_SPACING}mm")
        self.logger.info("=" * 80)

    def _setup_logging(self):
        """Configure logging system."""
        log_file = (
            self.log_dir / f"stage02_resampling_{datetime.now():%Y%m%d_%H%M%S}.log"
        )

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            ch = logging.StreamHandler()

            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
            )

            fh.setFormatter(formatter)
            ch.setFormatter(formatter)

            self.logger.addHandler(fh)
            self.logger.addHandler(ch)

    def handle_4d_volume(self, img: nib.Nifti1Image) -> Tuple[np.ndarray, Dict]:
        """
        Convert 4D temporal series to high-SNR 3D volume.

        Args:
            img: Input NIfTI image

        Returns:
            Tuple of (averaged_data, metrics)
        """
        data = img.get_fdata()

        if data.ndim != 4:
            return data, {"is_4d": False}

        num_frames = data.shape[3]
        self.logger.info(f"   4D volume detected: {data.shape}")
        self.logger.info(f"   Averaging {num_frames} temporal frames...")

        averaged = np.mean(data, axis=3)
        snr_gain = np.sqrt(num_frames)

        self.logger.info(f"   Collapsed to: {averaged.shape}")
        self.logger.info(f"   SNR gain: {snr_gain:.2f}x")

        metrics = {
            "is_4d": True,
            "num_frames": num_frames,
            "snr_gain": float(snr_gain),
            "original_shape_4d": data.shape,
        }

        return averaged, metrics

    def compute_com_alignment(self, data: np.ndarray, affine: np.ndarray) -> np.ndarray:
        """
        Align center of mass to grid center.

        Args:
            data: Image data
            affine: Current affine matrix

        Returns:
            Updated affine matrix
        """
        threshold = np.mean(data[data > 0]) * 0.1 if np.any(data > 0) else 0
        brain_mask = data > threshold

        if not np.any(brain_mask):
            self.logger.warning("   No brain tissue detected for CoM")
            return affine

        com_voxel = center_of_mass(brain_mask)
        com_world = nib.affines.apply_affine(affine, com_voxel)

        translation = -com_world
        aligned_affine = affine.copy()
        aligned_affine[:3, 3] += translation

        self.logger.info(f"   CoM (voxel): {np.round(com_voxel, 2)}")
        self.logger.info(f"   Translation: {np.round(translation, 2)} mm")

        return aligned_affine

    def resample_to_target(self, img: nib.Nifti1Image) -> nib.Nifti1Image:
        """
        Resample image to target geometry using cubic interpolation.

        Args:
            img: Input image (CoM-aligned)

        Returns:
            Resampled NIfTI image
        """
        from nilearn.image import resample_img

        self.logger.info(f"   Resampling to {self.TARGET_SHAPE}...")

        target_img = nib.Nifti1Image(np.zeros(self.TARGET_SHAPE), self.TARGET_AFFINE)

        resampled = resample_img(
            img,
            target_affine=target_img.affine,
            target_shape=self.TARGET_SHAPE,
            interpolation="continuous",
        )

        self.logger.info(f"   Output shape: {resampled.shape}")

        return resampled

    def calculate_volume_retention(
        self, original_data: np.ndarray, resampled_data: np.ndarray
    ) -> float:
        """
        Calculate volume retention percentage.

        Args:
            original_data: Original image data
            resampled_data: Resampled image data

        Returns:
            Retention percentage (0-100)
        """
        original_volume = np.sum(original_data > 0)
        resampled_volume = np.sum(resampled_data > 0)

        if original_volume == 0:
            return 0.0

        retention = (resampled_volume / original_volume) * 100
        return float(retention)

    def process_single(self, input_file: Path) -> Dict:
        """
        Process single subject through complete pipeline.

        Pipeline Steps:
        1. Load NIfTI
        2. Handle 4D volumes (temporal averaging)
        3. Create isotropic affine matrix
        4. Center of mass alignment
        5. Resample to target geometry
        6. Quality metrics calculation
        7. Save output

        Args:
            input_file: Path to input NIfTI file

        Returns:
            Processing results dictionary
        """
        start_time = datetime.now()
        subject_id = input_file.stem.replace(".nii", "")

        try:
            self.logger.info("=" * 80)
            self.logger.info(f"Processing: {subject_id}")
            self.logger.info("=" * 80)

            img = nib.load(input_file)
            original_shape = img.shape
            original_spacing = img.header.get_zooms()[:3]

            self.logger.info(f"   Original: {original_shape}")
            self.logger.info(f"   Spacing: {np.round(original_spacing, 2)} mm")

            data, temporal_metrics = self.handle_4d_volume(img)
            original_data_3d = data.copy()

            fresh_affine = np.eye(4)
            fresh_affine[:3, :3] = np.diag([1.0, 1.0, 1.0])
            center_offset = -np.array(data.shape) / 2.0
            fresh_affine[:3, 3] = center_offset

            aligned_affine = self.compute_com_alignment(data, fresh_affine)
            img_aligned = nib.Nifti1Image(data, aligned_affine)

            img_resampled = self.resample_to_target(img_aligned)

            if img_resampled.shape != self.TARGET_SHAPE:
                raise ValueError(
                    f"Shape mismatch: {img_resampled.shape} != {self.TARGET_SHAPE}"
                )

            resampled_data = img_resampled.get_fdata()
            volume_retention = self.calculate_volume_retention(
                original_data_3d, resampled_data
            )

            output_file = self.output_dir / f"{subject_id}_resampled.nii.gz"
            nib.save(img_resampled, output_file)

            processing_time = (datetime.now() - start_time).total_seconds()
            file_size_mb = output_file.stat().st_size / (1024 * 1024)

            result = {
                "subject_id": subject_id,
                "status": "success",
                "original_shape": str(original_shape),
                "original_spacing": str(tuple(np.round(original_spacing, 2))),
                "final_shape": str(self.TARGET_SHAPE),
                "final_spacing": str((self.TARGET_SPACING,) * 3),
                "volume_retention_pct": round(volume_retention, 2),
                "processing_time_sec": round(processing_time, 2),
                "file_size_mb": round(file_size_mb, 2),
                "output_file": str(output_file),
            }

            if temporal_metrics["is_4d"]:
                result.update(
                    {
                        "was_4d": True,
                        "num_frames": temporal_metrics["num_frames"],
                        "snr_gain": round(temporal_metrics["snr_gain"], 2),
                    }
                )

            self.logger.info(f"   Volume retention: {volume_retention:.1f}%")
            self.logger.info(f"   Success in {processing_time:.2f}s")

            return result

        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()

            self.logger.error(f"   Failed: {str(e)}")

            return {
                "subject_id": subject_id,
                "status": "failed",
                "error": str(e),
                "processing_time_sec": round(processing_time, 2),
            }

    def run_batch(self, skip_existing: bool = True) -> pd.DataFrame:
        """
        Process all subjects in input directory.

        Args:
            skip_existing: Skip subjects with existing output files

        Returns:
            DataFrame with processing results
        """
        input_files = sorted(self.input_dir.glob("*.nii.gz"))

        if not input_files:
            self.logger.error(f"No input files found in {self.input_dir}")
            return pd.DataFrame()

        self.logger.info(f"Found {len(input_files)} input files")

        if skip_existing:
            input_files = [
                f
                for f in input_files
                if not (
                    self.output_dir / f"{f.stem.replace('.nii', '')}_resampled.nii.gz"
                ).exists()
            ]
            self.logger.info(f"Processing {len(input_files)} new subjects")

        results = []
        for input_file in tqdm(input_files, desc="Resampling"):
            result = self.process_single(input_file)
            results.append(result)

        df_results = pd.DataFrame(results)

        self._print_summary(df_results)
        self._save_report(df_results)

        return df_results

    def _print_summary(self, df: pd.DataFrame):
        """Print processing summary."""
        total = len(df)
        success = df[df["status"] == "success"]
        failed = df[df["status"] == "failed"]

        self.logger.info("\n" + "=" * 80)
        self.logger.info("PROCESSING SUMMARY")
        self.logger.info("=" * 80)
        self.logger.info(f"Total: {total}")
        self.logger.info(f"Success: {len(success)} ({len(success)/total*100:.1f}%)")
        self.logger.info(f"Failed: {len(failed)}")

        if len(success) > 0:
            avg_retention = success["volume_retention_pct"].mean()
            min_retention = success["volume_retention_pct"].min()

            self.logger.info(f"\nVolume Retention:")
            self.logger.info(f"  Average: {avg_retention:.1f}%")
            self.logger.info(f"  Minimum: {min_retention:.1f}%")

            if "was_4d" in success.columns:
                num_4d = success["was_4d"].sum()
                self.logger.info(f"\n4D Volumes: {num_4d}")

        self.logger.info("=" * 80)

    def _save_report(self, df: pd.DataFrame):
        """Save processing report."""
        csv_path = self.output_dir / "stage02_resampling_report.csv"
        df.to_csv(csv_path, index=False)

        self.logger.info(f"\nReport saved: {csv_path}")
