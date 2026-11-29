"""
Stage 04: Skull Stripping & Filename Standardization
Uses template-based masking + Regex ID extraction for ADNI messy filenames
"""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
from nilearn.datasets import load_mni152_brain_mask
from nilearn.image import resample_to_img


class Stage04_SkullStripper:
    """
    Applies MNI template mask + Standardizes filenames using regex
    """

    def __init__(self, input_dir: Path, output_dir: Path, mask_threshold: float = 0.5):
        """
        Initialize skull stripping stage

        Parameters:
        -----------
        input_dir : Path
            Directory containing MNI-normalized images (messy filenames)
        output_dir : Path
            Directory for clean skull-stripped outputs
        mask_threshold : float
            Threshold for binarizing template mask (default: 0.5)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.mask_threshold = mask_threshold

        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load MNI brain mask (cached)
        self.logger.info("Loading MNI152 brain mask...")
        self.mni_mask_img = load_mni152_brain_mask(resolution=2)

        self.logger.info(f"MNI Mask shape: {self.mni_mask_img.shape}")
        self.logger.info(f"Stage 04 initialized")

    def extract_subject_id(self, filename: str) -> Tuple[str, bool]:
        """
        Extract Subject ID using REGEX (handles messy ADNI filenames)

        Pattern: XXX_S_YYYY (e.g., 002_S_0729)

        Parameters:
        -----------
        filename : str
            Input filename (can be messy)

        Returns:
        --------
        tuple
            (subject_id, success_flag)
        """
        # Try regex pattern
        match = re.search(r"(\d{3}_S_\d{4})", filename)

        if match:
            subject_id = match.group(1)
            return subject_id, True
        else:
            # Fallback: use first part before extension
            self.logger.warning(f"Regex failed for: {filename}, using fallback")
            subject_id = filename.split(".nii")[0]
            return subject_id, False

    def _resample_mask_to_image(self, image_nib: nib.Nifti1Image) -> np.ndarray:
        """
        Resample MNI mask to match input image dimensions

        Parameters:
        -----------
        image_nib : nibabel.Nifti1Image
            Target image (NIfTI object)

        Returns:
        --------
        np.ndarray
            Resampled binary mask (same shape as input)
        """
        # Check if shapes match
        if self.mni_mask_img.shape == image_nib.shape:
            # Perfect match, just binarize
            return (self.mni_mask_img.get_fdata() > self.mask_threshold).astype(
                np.float32
            )

        self.logger.info(
            f"Resampling mask: {self.mni_mask_img.shape} → {image_nib.shape}"
        )

        # Resample mask to input image space
        resampled_mask_img = resample_to_img(
            source_img=self.mni_mask_img,
            target_img=image_nib,
            interpolation="nearest",  # Preserve binary mask
            copy=True,
        )

        # Binarize
        mask_data = (resampled_mask_img.get_fdata() > self.mask_threshold).astype(
            np.float32
        )

        return mask_data

    def _remove_artifacts(self, data: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Remove negative values and NaNs from image

        Parameters:
        -----------
        data : np.ndarray
            Input image data

        Returns:
        --------
        tuple
            (cleaned_data, stats_dict)
        """
        # Count artifacts before cleaning
        n_negative = int((data < 0).sum())
        n_nan = int(np.isnan(data).sum())
        n_inf = int(np.isinf(data).sum())

        # Fix NaNs and Infs
        data_clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        # Clip negative values to zero
        data_clean = np.maximum(data_clean, 0.0)

        stats = {
            "artifacts_found": {
                "negative_voxels": n_negative,
                "nan_voxels": n_nan,
                "inf_voxels": n_inf,
            },
            "intensity_before": {
                "min": float(np.nanmin(data)) if not np.isnan(data).all() else 0.0,
                "max": float(np.nanmax(data)) if not np.isnan(data).all() else 0.0,
                "mean": float(np.nanmean(data)),
            },
            "intensity_after": {
                "min": float(data_clean.min()),
                "max": float(data_clean.max()),
                "mean": float(data_clean.mean()),
            },
        }

        return data_clean, stats

    def process_single(self, input_file: Path) -> Dict:
        """
        Process single subject with filename standardization

        Parameters:
        -----------
        input_file : Path
            Path to input NIfTI file (messy filename)

        Returns:
        --------
        dict
            Processing results
        """
        start_time = datetime.now()

        # Extract clean Subject ID using REGEX
        subject_id, regex_success = self.extract_subject_id(input_file.name)

        try:
            self.logger.info(f"Processing {input_file.name} → {subject_id}")

            # Load image
            img = nib.load(input_file)
            data = img.get_fdata()
            affine = img.affine
            header = img.header

            # Step 1: Remove artifacts (negatives, NaNs)
            data_clean, artifact_stats = self._remove_artifacts(data)

            # Step 2: Get brain mask (resample if needed)
            mask = self._resample_mask_to_image(img)

            # Step 3: Apply brain mask
            brain_data = data_clean * mask

            # Calculate brain statistics
            brain_voxels = int((mask > 0).sum())
            brain_mean = float(brain_data[mask > 0].mean()) if brain_voxels > 0 else 0.0
            brain_std = float(brain_data[mask > 0].std()) if brain_voxels > 0 else 0.0

            # Create CLEAN output filename
            output_filename = f"{subject_id}_skullstripped.nii.gz"
            output_file = self.output_dir / output_filename

            # Save brain-only image
            brain_img = nib.Nifti1Image(brain_data, affine, header)
            nib.save(brain_img, output_file)

            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                "subject_id": subject_id,
                "status": "success",
                "input_file": str(input_file.name),
                "output_file": output_filename,
                "regex_extraction": regex_success,
                "image_shape": list(data.shape),
                "mask_shape": list(mask.shape),
                "mask_resampled": mask.shape != self.mni_mask_img.shape,
                "brain_voxels": brain_voxels,
                "brain_intensity": {"mean": brain_mean, "std": brain_std},
                "artifact_removal": artifact_stats,
                "processing_time": processing_time,
            }

            self.logger.info(
                f"✓ {subject_id} | Brain: {brain_voxels:,} voxels | "
                f"{processing_time:.2f}s"
            )
            return result

        except Exception as e:
            self.logger.error(f"✗ {subject_id} failed: {str(e)}")
            return {
                "subject_id": subject_id,
                "status": "failed",
                "input_file": str(input_file.name),
                "error": str(e),
                "processing_time": (datetime.now() - start_time).total_seconds(),
            }

    def run_batch(self) -> Dict:
        """
        Process all subjects in batch (scans for ALL .nii and .nii.gz files)

        Returns:
        --------
        dict
            Batch processing summary
        """
        self.logger.info("=" * 70)
        self.logger.info("STAGE 04: SKULL STRIPPING & FILENAME STANDARDIZATION")
        self.logger.info("=" * 70)

        # Get ALL NIfTI files (both .nii and .nii.gz)
        input_files = []
        input_files.extend(self.input_dir.glob("*.nii.gz"))
        input_files.extend(self.input_dir.glob("*.nii"))
        input_files = sorted(set(input_files))  # Remove duplicates

        if not input_files:
            self.logger.warning(f"No NIfTI files found in {self.input_dir}")
            return {
                "status": "failed",
                "message": "No input files found",
                "results": [],
            }

        self.logger.info(f"Found {len(input_files)} files to process")

        start_time = datetime.now()
        results = []

        # Process each file
        for input_file in input_files:
            result = self.process_single(input_file)
            results.append(result)

        # Calculate summary
        total_time = (datetime.now() - start_time).total_seconds()
        successful = [r for r in results if r["status"] == "success"]
        failed = [r for r in results if r["status"] == "failed"]

        # Calculate aggregate statistics
        if successful:
            total_artifacts = sum(
                r["artifact_removal"]["artifacts_found"]["negative_voxels"]
                + r["artifact_removal"]["artifacts_found"]["nan_voxels"]
                + r["artifact_removal"]["artifacts_found"]["inf_voxels"]
                for r in successful
            )
            avg_brain_intensity = float(
                np.mean([r["brain_intensity"]["mean"] for r in successful])
            )
            regex_success_count = sum(1 for r in successful if r["regex_extraction"])
        else:
            total_artifacts = 0
            avg_brain_intensity = 0.0
            regex_success_count = 0

        summary = {
            "status": "completed",
            "total_files": len(input_files),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": f"{len(successful)/len(results)*100:.1f}%",
            "total_time_minutes": total_time / 60,
            "avg_time_per_subject": total_time / len(results) if results else 0,
            "filename_standardization": {
                "regex_success": regex_success_count,
                "regex_failed": len(successful) - regex_success_count,
            },
            "statistics": {
                "total_artifacts_removed": total_artifacts,
                "avg_brain_intensity": avg_brain_intensity,
            },
            "results": results,
        }

        self.logger.info("=" * 70)
        self.logger.info("PROCESSING COMPLETED")
        self.logger.info(f"Successful: {len(successful)}/{len(results)}")
        self.logger.info(f"Failed: {len(failed)}/{len(results)}")
        self.logger.info(f"Regex Success: {regex_success_count}/{len(successful)}")
        self.logger.info(f"Total artifacts removed: {total_artifacts:,}")
        self.logger.info(f"Total time: {total_time/60:.1f} minutes")
        self.logger.info("=" * 70)

        return summary
