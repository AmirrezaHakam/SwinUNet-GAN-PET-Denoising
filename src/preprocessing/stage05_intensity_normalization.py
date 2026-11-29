"""
Stage 05: Intensity Normalization
Normalizes PET image intensities to [0, 1] range while preserving background=0
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, List
import logging
from datetime import datetime
from tqdm import tqdm


class Stage05_IntensityNormalizer:
    """
    Intensity normalization for PET images
    """

    def __init__(self, input_dir: Path, output_dir: Path):
        """
        Initialize intensity normalizer

        Parameters:
        -----------
        input_dir : Path
            Directory containing skull-stripped NIfTI files
        output_dir : Path
            Directory for normalized outputs
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Stage 05 initialized: Intensity Normalization")

    def _get_input_files(self) -> List[Path]:
        """
        Get all skull-stripped input files

        Handles both naming patterns:
        - *_skull_stripped.nii.gz (with underscore)
        - *_skullstripped.nii.gz (without underscore)
        """
        # Pattern 1: with underscore
        files_pattern1 = list(self.input_dir.glob("*_skull_stripped.nii.gz"))

        # Pattern 2: without underscore
        files_pattern2 = list(self.input_dir.glob("*_skullstripped.nii.gz"))

        # Combine and remove duplicates
        all_files = sorted(set(files_pattern1 + files_pattern2))

        self.logger.info(f"Found {len(all_files)} input files")
        self.logger.info(f"  - Pattern *_skull_stripped.nii.gz: {len(files_pattern1)}")
        self.logger.info(f"  - Pattern *_skullstripped.nii.gz: {len(files_pattern2)}")

        return all_files

    def _generate_output_filename(self, input_path: Path) -> str:
        """
        Generate output filename by replacing skull stripping suffix

        Examples:
        - 002_S_0729_2010-07-29_mni_skull_stripped.nii.gz
          → 002_S_0729_2010-07-29_mni_intensity_normalized.nii.gz

        - 002_S_0729_skullstripped.nii.gz
          → 002_S_0729_intensity_normalized.nii.gz
        """
        filename = input_path.name

        # Replace both patterns
        if "_skull_stripped.nii.gz" in filename:
            output_name = filename.replace(
                "_skull_stripped.nii.gz", "_intensity_normalized.nii.gz"
            )
        elif "_skullstripped.nii.gz" in filename:
            output_name = filename.replace(
                "_skullstripped.nii.gz", "_intensity_normalized.nii.gz"
            )
        else:
            # Fallback: just add suffix before .nii.gz
            output_name = filename.replace(".nii.gz", "_intensity_normalized.nii.gz")

        return output_name

    def _normalize_intensity(self, data: np.ndarray) -> np.ndarray:
        """
        Normalize intensity to [0, 1] while keeping background=0

        Parameters:
        -----------
        data : np.ndarray
            Input image data

        Returns:
        --------
        np.ndarray
            Normalized image with values in [0, 1]
        """
        # Create brain mask (non-zero voxels)
        brain_mask = data > 0

        if not brain_mask.any():
            self.logger.warning("Empty brain mask! Returning zeros.")
            return np.zeros_like(data, dtype=np.float32)

        # Get brain voxels
        brain_voxels = data[brain_mask]

        # Normalize to [0, 1]
        min_val = brain_voxels.min()
        max_val = brain_voxels.max()

        if max_val - min_val < 1e-10:
            self.logger.warning("Near-constant intensity! Setting to 0.5")
            normalized = np.zeros_like(data, dtype=np.float32)
            normalized[brain_mask] = 0.5
            return normalized

        # Apply normalization only to brain
        normalized = np.zeros_like(data, dtype=np.float32)
        normalized[brain_mask] = (brain_voxels - min_val) / (max_val - min_val)

        return normalized

    def _validate_output(self, data: np.ndarray) -> Dict[str, bool]:
        """
        Validate normalized output

        Returns:
        --------
        dict
            Validation results
        """
        brain_mask = data > 0

        # Check 1: Range [0, 1]
        valid_range = (data.min() >= 0) and (data.max() <= 1)

        # Check 2: Background = 0
        valid_background = np.all(data[~brain_mask] == 0)

        # Check 3: Brain values in (0, 1)
        if brain_mask.any():
            brain_vals = data[brain_mask]
            valid_brain = (brain_vals.min() >= 0) and (brain_vals.max() <= 1)
        else:
            valid_brain = False

        return {
            "valid_range": valid_range,
            "valid_background": valid_background,
            "valid_brain": valid_brain,
        }

    def process_single(self, input_file: Path) -> Dict:
        """
        Process single subject with intensity normalization

        Parameters:
        -----------
        input_file : Path
            Path to input skull-stripped file

        Returns:
        --------
        dict
            Processing results
        """
        start_time = datetime.now()
        subject_id = input_file.stem.replace(".nii", "")

        try:
            # Load image
            img = nib.load(input_file)
            data = img.get_fdata()

            # Store original stats
            brain_mask = data > 0
            if brain_mask.any():
                original_min = data[brain_mask].min()
                original_max = data[brain_mask].max()
                original_mean = data[brain_mask].mean()
            else:
                original_min = original_max = original_mean = 0.0

            # Normalize intensity
            normalized_data = self._normalize_intensity(data)

            # Validate output
            validation = self._validate_output(normalized_data)

            # Calculate stats
            if brain_mask.any():
                normalized_min = normalized_data[brain_mask].min()
                normalized_max = normalized_data[brain_mask].max()
                normalized_mean = normalized_data[brain_mask].mean()
            else:
                normalized_min = normalized_max = normalized_mean = 0.0

            # Generate output filename (preserves full original name)
            output_filename = self._generate_output_filename(input_file)
            output_path = self.output_dir / output_filename

            # Save normalized image
            normalized_img = nib.Nifti1Image(
                normalized_data.astype(np.float32), img.affine, img.header
            )
            nib.save(normalized_img, output_path)

            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                "subject_id": subject_id,
                "status": "success",
                "input_file": str(input_file),
                "output_file": str(output_path),
                "original_stats": {
                    "min": float(original_min),
                    "max": float(original_max),
                    "mean": float(original_mean),
                },
                "normalized_stats": {
                    "min": float(normalized_min),
                    "max": float(normalized_max),
                    "mean": float(normalized_mean),
                },
                "validation": validation,
                "processing_time": processing_time,
            }

            if all(validation.values()):
                self.logger.info(f"✓ {subject_id} normalized successfully")
            else:
                self.logger.warning(f"⚠ {subject_id} validation failed: {validation}")

            return result

        except Exception as e:
            self.logger.error(f"✗ {subject_id} failed: {str(e)}")

            result = {
                "subject_id": subject_id,
                "status": "failed",
                "error": str(e),
                "input_file": str(input_file),
                "processing_time": (datetime.now() - start_time).total_seconds(),
            }

            return result

    def run_batch(self, skip_existing: bool = False) -> Dict:
        """
        Process all subjects in batch with progress bar

        Parameters:
        -----------
        skip_existing : bool
            Skip files that already have normalized outputs

        Returns:
        --------
        dict
            Processing summary with all results
        """
        self.logger.info("=" * 70)
        self.logger.info("STAGE 05: INTENSITY NORMALIZATION")
        self.logger.info("=" * 70)

        # Get input files
        input_files = self._get_input_files()

        if not input_files:
            self.logger.warning("No input files found!")
            return {
                "status": "failed",
                "message": "No input files found",
                "total": 0,
                "successful": 0,
                "failed": 0,
                "skipped": 0,
                "results": [],
            }

        # Filter existing if needed
        files_to_process = []
        skipped_count = 0

        for f in input_files:
            output_file = self._generate_output_filename(f)
            output_path = self.output_dir / output_file

            if skip_existing and output_path.exists():
                skipped_count += 1
                continue

            files_to_process.append(f)

        self.logger.info(f"Total files: {len(input_files)}")
        self.logger.info(f"To process: {len(files_to_process)}")
        if skip_existing:
            self.logger.info(f"Skipped (existing): {skipped_count}")

        if not files_to_process:
            self.logger.info("All files already processed!")
            return {
                "status": "completed",
                "total": len(input_files),
                "successful": 0,
                "failed": 0,
                "skipped": skipped_count,
                "results": [],
            }

        # Process with progress bar
        results = []
        start_time = datetime.now()

        for input_file in tqdm(
            files_to_process,
            desc="🔄 Normalizing",
            unit="file",
            ncols=100,
            bar_format="{l_bar}{bar:30}{r_bar}",
        ):
            result = self.process_single(input_file)
            results.append(result)

        # Calculate summary
        total_time = (datetime.now() - start_time).total_seconds()
        successful = sum(1 for r in results if r["status"] == "success")
        failed = len(results) - successful

        summary = {
            "status": "completed",
            "total": len(input_files),
            "successful": successful,
            "failed": failed,
            "skipped": skipped_count,
            "success_rate": f"{successful/len(results)*100:.1f}%" if results else "0%",
            "total_time": total_time,
            "avg_time_per_file": total_time / len(results) if results else 0,
            "results": results,
        }

        self.logger.info("=" * 70)
        self.logger.info("PROCESSING COMPLETED")
        self.logger.info(f"Successful: {successful}/{len(results)}")
        self.logger.info(f"Failed: {failed}/{len(results)}")
        self.logger.info(f"Skipped: {skipped_count}")
        self.logger.info(f"Total time: {total_time:.2f}s")
        self.logger.info("=" * 70)

        return summary
