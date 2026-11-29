"""
Stage 03: Spatial Normalization to MNI Space
Production-ready implementation with memory management and robust QC
"""

import gc
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict

import ants
import numpy as np


class Stage03_SpatialNormalizer:
    """
    Normalize PET images to MNI152 space using ANTs registration

    Design decisions:
    - Affine-only registration (no SyN deformable): Safer for low-dose PET
      to avoid introducing artifacts from aggressive deformation
    - Mattes (Mutual Information): Standard for PET-to-MRI cross-modality
    - Linear interpolation: Preserves quantitative PET values
    """

    def __init__(self, output_dir: Path, use_syn: bool = False):
        """
        Initialize normalizer

        Args:
            output_dir: Output directory for normalized images
            use_syn: If True, add SyN deformable stage (NOT recommended for PET)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.transforms_dir = self.output_dir / "transforms"
        self.transforms_dir.mkdir(exist_ok=True)

        self.use_syn = use_syn

        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Load MNI template
        self.logger.info("Loading MNI152 template...")
        self.mni_template = ants.get_ants_data("mni")
        self.mni_img = ants.image_read(self.mni_template)

        # Create brain mask for MNI (exclude background)
        self.mni_mask = self.mni_img.numpy() > 0.1 * self.mni_img.numpy().max()

        self.logger.info(f"✓ MNI template: {self.mni_img.shape}")
        self.logger.info(f"✓ Brain voxels: {self.mni_mask.sum():,}")

    def _calculate_brain_similarity(
        self, fixed_data: np.ndarray, moving_data: np.ndarray, mask: np.ndarray
    ) -> float:
        """
        Calculate correlation only within brain mask (excludes background)

        Args:
            fixed_data: MNI template data
            moving_data: Registered PET data
            mask: Brain mask (True for brain voxels)

        Returns:
            Pearson correlation coefficient (brain-only)
        """
        if mask.sum() < 100:
            return 0.0

        fixed_brain = fixed_data[mask].flatten()
        moving_brain = moving_data[mask].flatten()

        # Ensure valid data
        if fixed_brain.std() < 1e-6 or moving_brain.std() < 1e-6:
            return 0.0

        correlation = np.corrcoef(fixed_brain, moving_brain)[0, 1]
        return float(correlation)

    def process_single(self, input_file: Path) -> Dict:
        """
        Normalize single subject to MNI space

        Args:
            input_file: Path to resampled NIfTI file

        Returns:
            Dictionary with processing results
        """
        subject_id = input_file.stem.replace("_resampled.nii", "").replace(
            "_resampled", ""
        )
        start_time = datetime.now()

        # Variables for cleanup
        moving_img = None
        registration = None
        warped_img = None

        try:
            # Load input image
            self.logger.info(f"Processing {subject_id}...")
            moving_img = ants.image_read(str(input_file))

            # Registration: Rigid + Affine (Mattes metric)
            transform_type = "SyN" if self.use_syn else "Affine"

            registration = ants.registration(
                fixed=self.mni_img,
                moving=moving_img,
                type_of_transform=transform_type,
                aff_metric="mattes",
                aff_iterations=(2100, 1200, 1200, 10),
                aff_shrink_factors=(6, 4, 2, 1),
                aff_smoothing_sigmas=(3, 2, 1, 0),
                verbose=False,
            )

            # Apply transforms with LINEAR interpolation (preserve PET values)
            warped_img = ants.apply_transforms(
                fixed=self.mni_img,
                moving=moving_img,
                transformlist=registration["fwdtransforms"],
                interpolator="linear",  # Critical for quantitative PET
                verbose=False,
            )

            # Save normalized image
            output_file = self.output_dir / f"{subject_id}_normalized.nii.gz"
            ants.image_write(warped_img, str(output_file))

            # Save transformation matrix
            transform_file = self.transforms_dir / f"{subject_id}_transform.mat"
            if registration["fwdtransforms"]:
                import shutil

                shutil.copy(registration["fwdtransforms"][0], transform_file)

            # Calculate brain-only similarity (realistic QC)
            similarity = self._calculate_brain_similarity(
                fixed_data=self.mni_img.numpy(),
                moving_data=warped_img.numpy(),
                mask=self.mni_mask,
            )

            # Check for negative values (should not happen with linear interpolation)
            warped_data = warped_img.numpy()
            has_negatives = (warped_data < 0).any()
            min_value = float(warped_data.min())
            max_value = float(warped_data.max())

            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                "subject_id": subject_id,
                "status": "success",
                "input_file": str(input_file),
                "output_file": str(output_file),
                "transform_file": str(transform_file),
                "transform_type": transform_type,
                "brain_similarity": similarity,
                "has_negatives": has_negatives,
                "intensity_range": [min_value, max_value],
                "final_shape": warped_img.shape,
                "processing_time": processing_time,
            }

            self.logger.info(
                f"✓ {subject_id} | Sim: {similarity:.3f} | "
                f"Range: [{min_value:.2f}, {max_value:.2f}] | "
                f"{processing_time:.1f}s"
            )

            return result

        except Exception as e:
            self.logger.error(f"✗ {subject_id} failed: {str(e)}")
            processing_time = (datetime.now() - start_time).total_seconds()

            return {
                "subject_id": subject_id,
                "status": "failed",
                "error": str(e),
                "processing_time": processing_time,
            }

        finally:
            # CRITICAL: Explicit memory cleanup for ANTsPy C++ objects
            del moving_img
            del registration
            del warped_img
            gc.collect()  # Force garbage collection
