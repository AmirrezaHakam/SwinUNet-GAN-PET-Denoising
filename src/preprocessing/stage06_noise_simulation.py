"""
Stage 06: Low-Dose PET Noise Simulation
========================================

Simulates realistic Poisson noise to create synthetic low-dose PET scans
for training denoising deep learning models.

Physical Background:
-------------------
PET imaging follows Poisson statistics due to radioactive decay.
Lower radiation dose = fewer detected photons = higher noise variance.

Dose Reduction Factor (DRF):
- DRF=2  → 50% dose (mild noise)
- DRF=10 → 10% dose (medium noise)
- DRF=20 → 5% dose (severe noise - main challenge)

Mathematical Model:
------------------
For normalized data I ∈ [0,1]:

1. Scale to photon counts: C = I × SCALE_FACTOR
2. Apply dose reduction:   C_low = C / DRF
3. Add Poisson noise:      C_noisy = Poisson(C_low)
4. Rescale back:           I_noisy = (C_noisy × DRF) / SCALE_FACTOR

Author: Medical Imaging ML Pipeline
Version: 1.0
Dataset: ADNI PET (Normalized)
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, List, Tuple
import logging
from datetime import datetime
from tqdm import tqdm
import json


class Stage06_NoiseSimulation:
    """
    Simulate Poisson noise for low-dose PET reconstruction challenge

    Parameters
    ----------
    base_dir : Path
        Base processing directory
    scale_factor : float
        Photon count scale (higher = less relative noise)
    drfs : List[int]
        Dose Reduction Factors to simulate
    random_seed : int
        Random seed for reproducibility
    """

    # ═══════════════════════════════════════════════════════════════════════
    # PHYSICAL CONSTANTS
    # ═══════════════════════════════════════════════════════════════════════

    SCALE_FACTOR = 1000.0  # Reference photon count scale
    DEFAULT_DRFS = [2, 10, 20]  # 50%, 10%, 5% dose levels
    RANDOM_SEED = 42

    def __init__(
        self,
        base_dir: Path,
        scale_factor: float = SCALE_FACTOR,
        drfs: List[int] = None,
        random_seed: int = RANDOM_SEED,
    ):
        """Initialize noise simulator"""

        self.base_dir = Path(base_dir)
        self.input_dir = self.base_dir / "stage05_intensity_normalized"
        self.output_dir = self.base_dir / "stage06_simulated_noise"

        self.scale_factor = scale_factor
        self.drfs = drfs if drfs is not None else self.DEFAULT_DRFS
        self.random_seed = random_seed

        # Set random seed for reproducibility
        np.random.seed(self.random_seed)

        # Create output directories for each DRF level
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for drf in self.drfs:
            (self.output_dir / f"DRF{drf}").mkdir(exist_ok=True)

        # Setup logging
        self._setup_logging()

        self.logger.info("=" * 80)
        self.logger.info("STAGE 06: LOW-DOSE PET NOISE SIMULATION")
        self.logger.info("=" * 80)
        self.logger.info(f"Input:         {self.input_dir}")
        self.logger.info(f"Output:        {self.output_dir}")
        self.logger.info(f"Scale Factor:  {self.scale_factor}")
        self.logger.info(f"DRF Levels:    {self.drfs} (50%, 10%, 5% dose)")
        self.logger.info(f"Random Seed:   {self.random_seed}")
        self.logger.info("=" * 80)

    def _setup_logging(self):
        """Configure logging system"""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    # ═══════════════════════════════════════════════════════════════════════
    # NOISE GENERATION
    # ═══════════════════════════════════════════════════════════════════════

    def add_poisson_noise(
        self, clean_data: np.ndarray, drf: int
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Add Poisson noise to simulate low-dose PET acquisition

        Algorithm:
        ----------
        1. Convert normalized intensities to "photon counts"
        2. Reduce dose by DRF (simulate fewer photons)
        3. Sample from Poisson distribution (quantum noise)
        4. Scale back to [0,1] range

        Parameters
        ----------
        clean_data : np.ndarray
            Normalized clean image [0, 1]
        drf : int
            Dose Reduction Factor (2=50%, 10=10%, 20=5%)

        Returns
        -------
        noisy_data : np.ndarray
            Noisy image [0, 1]
        metrics : dict
            Noise statistics (SNR, PSNR, RMSE, MAE)
        """

        # Step 1: Scale to "photon counts"
        counts_full_dose = clean_data * self.scale_factor

        # Step 2: Reduce dose (simulate lower photon count)
        counts_low_dose = counts_full_dose / drf

        # Step 3: Apply Poisson noise (only to non-zero voxels)
        mask = counts_low_dose > 0
        noisy_counts = np.zeros_like(counts_low_dose)

        if mask.any():
            # Poisson sampling (realistic quantum noise)
            noisy_counts[mask] = np.random.poisson(counts_low_dose[mask])

        # Step 4: Scale back to [0, 1] range
        noisy_data = (noisy_counts * drf) / self.scale_factor

        # Clip to valid range (Poisson can occasionally exceed expectation)
        noisy_data = np.clip(noisy_data, 0.0, 1.0)

        # Calculate quality metrics
        metrics = self._calculate_noise_metrics(clean_data, noisy_data, mask)

        return noisy_data, metrics

    def _calculate_noise_metrics(
        self, clean: np.ndarray, noisy: np.ndarray, mask: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate noise quality metrics (brain-only)

        Metrics:
        --------
        - SNR (dB): Signal-to-Noise Ratio
        - PSNR (dB): Peak Signal-to-Noise Ratio
        - RMSE: Root Mean Square Error
        - MAE: Mean Absolute Error

        Returns
        -------
        dict
            Quality metrics
        """

        if not mask.any():
            return {"snr_db": 0.0, "psnr_db": 0.0, "rmse": 0.0, "mae": 0.0}

        clean_brain = clean[mask]
        noisy_brain = noisy[mask]

        # Root Mean Square Error
        rmse = np.sqrt(np.mean((clean_brain - noisy_brain) ** 2))

        # Mean Absolute Error
        mae = np.mean(np.abs(clean_brain - noisy_brain))

        # Signal-to-Noise Ratio (dB)
        signal_power = np.mean(clean_brain**2)
        noise_power = np.mean((clean_brain - noisy_brain) ** 2)

        if noise_power > 1e-10:
            snr_db = 10 * np.log10(signal_power / noise_power)
        else:
            snr_db = 100.0  # Very high SNR

        # Peak Signal-to-Noise Ratio (dB)
        max_value = 1.0  # Normalized range
        if rmse > 1e-10:
            psnr_db = 20 * np.log10(max_value / rmse)
        else:
            psnr_db = 100.0  # Very high PSNR

        return {
            "snr_db": float(snr_db),
            "psnr_db": float(psnr_db),
            "rmse": float(rmse),
            "mae": float(mae),
        }

    # ═══════════════════════════════════════════════════════════════════════
    # PROCESSING PIPELINE
    # ═══════════════════════════════════════════════════════════════════════

    def _get_input_files(self) -> List[Path]:
        """Get all normalized NIfTI files"""
        files = sorted(self.input_dir.glob("*_intensity_normalized.nii.gz"))
        self.logger.info(f"Found {len(files)} input files")
        return files

    def _generate_output_filename(self, input_file: Path, drf: int) -> Path:
        """
        Generate output filename with DRF suffix

        Example:
        --------
        002_S_0729_intensity_normalized.nii.gz
        -> DRF2/002_S_0729_normalized_DRF2.nii.gz
        """
        subject_id = input_file.stem.replace(".nii", "").replace(
            "_intensity_normalized", ""
        )
        output_filename = f"{subject_id}_normalized_DRF{drf}.nii.gz"
        output_path = self.output_dir / f"DRF{drf}" / output_filename

        return output_path

    def process_single(self, input_file: Path) -> Dict:
        """
        Process single subject: generate all DRF levels

        Parameters
        ----------
        input_file : Path
            Path to normalized NIfTI

        Returns
        -------
        dict
            Processing results for all DRF levels
        """

        subject_id = input_file.stem.replace(".nii", "").replace(
            "_intensity_normalized", ""
        )
        start_time = datetime.now()

        try:
            # Load clean image
            img = nib.load(str(input_file))
            clean_data = img.get_fdata()
            affine = img.affine
            header = img.header

            results_per_drf = {}

            # Generate noisy version for each DRF level
            for drf in self.drfs:
                # Add Poisson noise
                noisy_data, metrics = self.add_poisson_noise(clean_data, drf)

                # Generate output path
                output_file = self._generate_output_filename(input_file, drf)

                # Save noisy image (preserve metadata)
                noisy_img = nib.Nifti1Image(noisy_data, affine, header)
                nib.save(noisy_img, output_file)

                results_per_drf[f"DRF{drf}"] = {
                    "output_file": str(output_file),
                    "dose_percent": f"{100/drf:.0f}%",
                    "metrics": metrics,
                }

            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                "subject_id": subject_id,
                "status": "success",
                "input_file": str(input_file),
                "processing_time": processing_time,
                "drf_results": results_per_drf,
            }

            # Log summary
            drf_metrics = " | ".join(
                [
                    f"DRF{drf}: SNR={results_per_drf[f'DRF{drf}']['metrics']['snr_db']:.1f}dB"
                    for drf in self.drfs
                ]
            )

            self.logger.info(f"✓ {subject_id} | {drf_metrics} | {processing_time:.2f}s")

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

    def run_batch(self, skip_existing: bool = True) -> List[Dict]:
        """
        Run noise simulation on all subjects

        Parameters
        ----------
        skip_existing : bool
            Skip files that already exist

        Returns
        -------
        list
            Processing results for all subjects
        """

        input_files = self._get_input_files()

        if not input_files:
            self.logger.warning("No input files found!")
            return []

        self.logger.info(f"Processing {len(input_files)} subjects...")
        self.logger.info("=" * 80)

        results = []

        for input_file in tqdm(input_files, desc="Simulating noise"):
            # Check if all DRF versions exist
            if skip_existing:
                all_exist = all(
                    [
                        self._generate_output_filename(input_file, drf).exists()
                        for drf in self.drfs
                    ]
                )

                if all_exist:
                    subject_id = input_file.stem.replace(".nii", "").replace(
                        "_intensity_normalized", ""
                    )
                    self.logger.info(f"⊳ {subject_id} (all DRF levels exist, skipping)")
                    continue

            result = self.process_single(input_file)
            results.append(result)

        self.logger.info("=" * 80)
        self.logger.info("NOISE SIMULATION COMPLETED")
        self.logger.info("=" * 80)

        # Summary statistics
        successful = sum(1 for r in results if r["status"] == "success")
        failed = len(results) - successful

        self.logger.info(f"Successful: {successful}/{len(results)}")
        self.logger.info(f"Failed:     {failed}/{len(results)}")

        if successful > 0:
            avg_time = np.mean(
                [r["processing_time"] for r in results if r["status"] == "success"]
            )
            self.logger.info(f"Avg time:   {avg_time:.2f}s/subject")

        # Save report
        self._save_report(results)

        return results

    def _save_report(self, results: List[Dict]):
        """Save processing report as JSON"""

        report = {
            "stage": "Stage 06 - Noise Simulation",
            "timestamp": datetime.now().isoformat(),
            "configuration": {
                "scale_factor": self.scale_factor,
                "drfs": self.drfs,
                "dose_levels": [f"{100/drf:.0f}%" for drf in self.drfs],
                "random_seed": self.random_seed,
            },
            "summary": {
                "total_subjects": len(results),
                "successful": sum(1 for r in results if r["status"] == "success"),
                "failed": sum(1 for r in results if r["status"] == "failed"),
            },
            "results": results,
        }

        report_file = self.output_dir / "stage06_noise_simulation_report.json"

        with open(report_file, "w") as f:
            json.dump(report, f, indent=2)

        self.logger.info(f"Report saved: {report_file}")


# ═══════════════════════════════════════════════════════════════════════════
# STANDALONE EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python stage06_noise_simulation.py <base_dir>")
        sys.exit(1)

    base_dir = Path(sys.argv[1])

    processor = Stage06_NoiseSimulation(base_dir)
    results = processor.run_batch(skip_existing=False)

    print(f"\n✅ Stage 06 Complete!")
    print(f"Output: {processor.output_dir}")
