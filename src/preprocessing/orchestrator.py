"""
Legacy Orchestrator for early Phase 1 stages (Stage 01 -> 02a -> 02b).

Note: The full production preprocessing pipeline is modularized across
``stage01_dicom_converter`` through ``stage08_slice_extraction``.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import SimpleITK as sitk

from src.preprocessing.stage01_dicom_converter import DicomConverter


class Phase1Orchestrator:
    """
    Orchestrates Phase 1 pipeline execution with status tracking

    Manages:
    - Stage 01: DICOM → NIfTI Conversion
    - Stage 02a: Resampling to (1mm)³
    - Stage 02b: Intensity Normalization (99.5th percentile + Min-Max)
    """

    def __init__(
        self,
        raw_data_dir: Path,
        base_output_dir: Path,
        metadata_csv: Path,
        n_workers: int = 4,
    ):
        """
        Initialize orchestrator

        Parameters
        ----------
        raw_data_dir : Path
            Directory containing raw DICOM data
        base_output_dir : Path
            Base directory for all outputs
        metadata_csv : Path
            Path to metadata CSV file
        n_workers : int
            Number of parallel workers
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.base_output_dir = Path(base_output_dir)
        self.metadata_csv = Path(metadata_csv)
        self.n_workers = n_workers

        # ✅ Fix 2: تعریف output_dir
        self.output_dir = self.base_output_dir / "reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create stage directories
        self.stage01_dir = base_output_dir / "stage01_nifti_conversion"
        self.stage02a_dir = base_output_dir / "stage02a_resampled"
        self.stage02b_dir = base_output_dir / "stage02b_normalized"

        for dir_path in [self.stage01_dir, self.stage02a_dir, self.stage02b_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Initialize modules
        self.dicom_converter = DicomConverter(output_dir=self.stage01_dir)
        self.resampler = None
        self.normalizer = None

        # Setup logging
        self._setup_logging()

        # Load metadata
        self.metadata_df = pd.read_csv(metadata_csv)

        self.logger.info("=" * 80)
        self.logger.info("PHASE 1 ORCHESTRATOR INITIALIZED")
        self.logger.info("=" * 80)
        self.logger.info(f"Raw Data:     {self.raw_data_dir}")
        self.logger.info(f"Output Base:  {self.base_output_dir}")
        self.logger.info(f"Metadata CSV: {self.metadata_csv}")
        self.logger.info(f"Workers:      {self.n_workers}")
        self.logger.info(f"Total Subjects: {len(self.metadata_df)}")
        self.logger.info("=" * 80)

    def _setup_logging(self):
        """Configure logging"""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def process_stage_01(
        self, subject_ids: Optional[List[str]] = None, skip_existing: bool = True
    ) -> pd.DataFrame:
        """
        Execute Stage 01: DICOM to NIfTI Conversion

        Parameters
        ----------
        subject_ids : list, optional
            Specific subjects to process. If None, process all
        skip_existing : bool
            Skip subjects with existing outputs

        Returns
        -------
        pd.DataFrame
            Processing status for each subject
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("STAGE 01: DICOM → NIfTI CONVERSION")
        self.logger.info("=" * 80)

        # Determine subjects to process
        if subject_ids is None:
            subject_ids = self.metadata_df["Subject_ID"].tolist()

        results = []

        for subject_id in subject_ids:
            output_path = self.stage01_dir / f"{subject_id}.nii.gz"

            # Skip if exists
            if skip_existing and output_path.exists():
                self.logger.info(f"⏭️  Skipping {subject_id} (already exists)")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage01",
                        "status": "skipped",
                        "output_path": str(output_path),
                    }
                )
                continue

            # Find subject's DICOM directory
            subject_row = self.metadata_df[self.metadata_df["Subject_ID"] == subject_id]

            if subject_row.empty:
                self.logger.warning(f"⚠️  Subject {subject_id} not in metadata")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage01",
                        "status": "failed",
                        "error": "Not in metadata",
                    }
                )
                continue

            # Get DICOM directory from metadata or construct path
            dicom_dir = self.raw_data_dir / subject_id

            if not dicom_dir.exists():
                self.logger.error(f"❌ DICOM directory not found: {dicom_dir}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage01",
                        "status": "failed",
                        "error": "DICOM directory not found",
                    }
                )
                continue

            # Convert
            try:
                start_time = datetime.now()

                self.dicom_converter.convert_series(
                    dicom_dir=dicom_dir, output_path=output_path
                )

                elapsed = (datetime.now() - start_time).total_seconds()

                # Verify output
                img = sitk.ReadImage(str(output_path))
                shape = img.GetSize()

                self.logger.info(f"✅ {subject_id}: {shape} | {elapsed:.1f}s")

                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage01",
                        "status": "success",
                        "output_path": str(output_path),
                        "shape": str(shape),
                        "time_sec": elapsed,
                    }
                )

            except Exception as e:
                self.logger.error(f"❌ {subject_id}: {str(e)}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage01",
                        "status": "failed",
                        "error": str(e),
                    }
                )

        df_results = pd.DataFrame(results)

        # Save report
        self._save_stage_report(df_results, stage="stage01")

        return df_results

    def process_stage_02a(
        self, subject_ids: Optional[List[str]] = None, skip_existing: bool = True
    ) -> pd.DataFrame:
        """
        Execute Stage 02a: Resampling to (1mm)³

        Parameters
        ----------
        subject_ids : list, optional
            Specific subjects to process
        skip_existing : bool
            Skip subjects with existing outputs

        Returns
        -------
        pd.DataFrame
            Processing status for each subject
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("STAGE 02a: RESAMPLING TO (1mm)³")
        self.logger.info("=" * 80)

        # Find input files from Stage 01
        input_files = sorted(self.stage01_dir.glob("*.nii.gz"))

        if subject_ids is not None:
            input_files = [
                f for f in input_files if f.stem.replace(".nii", "") in subject_ids
            ]

        results = []

        for input_path in input_files:
            subject_id = input_path.stem.replace(".nii", "")
            output_path = self.stage02a_dir / f"{subject_id}_resampled.nii.gz"

            # Skip if exists
            if skip_existing and output_path.exists():
                self.logger.info(f"⏭️  Skipping {subject_id}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02a",
                        "status": "skipped",
                        "output_path": str(output_path),
                    }
                )
                continue

            try:
                start_time = datetime.now()

                # Load image
                img = sitk.ReadImage(str(input_path))
                original_spacing = img.GetSpacing()
                original_shape = img.GetSize()

                # Resample
                resampled_img = self.resampler.resample(img)

                # Save
                sitk.WriteImage(resampled_img, str(output_path))

                elapsed = (datetime.now() - start_time).total_seconds()

                new_spacing = resampled_img.GetSpacing()
                new_shape = resampled_img.GetSize()

                self.logger.info(
                    f"✅ {subject_id}: {original_shape} → {new_shape} | {elapsed:.1f}s"
                )

                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02a",
                        "status": "success",
                        "input_path": str(input_path),
                        "output_path": str(output_path),
                        "original_spacing": str(original_spacing),
                        "new_spacing": str(new_spacing),
                        "original_shape": str(original_shape),
                        "new_shape": str(new_shape),
                        "time_sec": elapsed,
                    }
                )

            except Exception as e:
                self.logger.error(f"❌ {subject_id}: {str(e)}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02a",
                        "status": "failed",
                        "error": str(e),
                    }
                )

        df_results = pd.DataFrame(results)
        self._save_stage_report(df_results, stage="stage02a")

        return df_results

    def process_stage_02b(
        self, subject_ids: Optional[List[str]] = None, skip_existing: bool = True
    ) -> pd.DataFrame:
        """
        Execute Stage 02b: Intensity Normalization

        Parameters
        ----------
        subject_ids : list, optional
            Specific subjects to process
        skip_existing : bool
            Skip subjects with existing outputs

        Returns
        -------
        pd.DataFrame
            Processing status for each subject
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("STAGE 02b: INTENSITY NORMALIZATION")
        self.logger.info("=" * 80)

        # Find input files from Stage 02a
        input_files = sorted(self.stage02a_dir.glob("*_resampled.nii.gz"))

        if subject_ids is not None:
            input_files = [
                f
                for f in input_files
                if f.stem.replace("_resampled.nii", "") in subject_ids
            ]

        results = []

        for input_path in input_files:
            subject_id = input_path.stem.replace("_resampled.nii", "")
            output_path = self.stage02b_dir / f"{subject_id}_normalized.nii.gz"

            # Skip if exists
            if skip_existing and output_path.exists():
                self.logger.info(f"⏭️  Skipping {subject_id}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02b",
                        "status": "skipped",
                        "output_path": str(output_path),
                    }
                )
                continue

            try:
                start_time = datetime.now()

                # Load image
                img = sitk.ReadImage(str(input_path))

                # Normalize
                normalized_img = self.normalizer.normalize(img)

                # Save
                sitk.WriteImage(normalized_img, str(output_path))

                elapsed = (datetime.now() - start_time).total_seconds()

                self.logger.info(f"✅ {subject_id}: Normalized | {elapsed:.1f}s")

                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02b",
                        "status": "success",
                        "input_path": str(input_path),
                        "output_path": str(output_path),
                        "time_sec": elapsed,
                    }
                )

            except Exception as e:
                self.logger.error(f"❌ {subject_id}: {str(e)}")
                results.append(
                    {
                        "subject_id": subject_id,
                        "stage": "stage02b",
                        "status": "failed",
                        "error": str(e),
                    }
                )

        df_results = pd.DataFrame(results)
        self._save_stage_report(df_results, stage="stage02b")

        return df_results

    def _save_stage_report(self, df: pd.DataFrame, stage: str):
        """
        Save stage processing report

        Parameters
        ----------
        df : pd.DataFrame
            Results dataframe
        stage : str
            Stage identifier
        """

        csv_path = self.output_dir / f"{stage}_report.csv"
        json_path = self.output_dir / f"{stage}_report.json"

        # Save CSV
        df.to_csv(csv_path, index=False)

        # Save JSON
        report = {
            "stage": stage,
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total": len(df),
                "success": int((df["status"] == "success").sum()),
                "failed": int((df["status"] == "failed").sum()),
                "skipped": int((df["status"] == "skipped").sum()),
            },
            "results": df.to_dict("records"),
        }

        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        self.logger.info(f"\n📄 Report saved:")
        self.logger.info(f"   CSV:  {csv_path}")
        self.logger.info(f"   JSON: {json_path}")

    def run_full_pipeline(
        self, subject_ids: Optional[List[str]] = None, skip_existing: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Execute full Phase 1 pipeline

        Parameters
        ----------
        subject_ids : list, optional
            Specific subjects to process
        skip_existing : bool
            Skip subjects with existing outputs

        Returns
        -------
        dict
            Results for each stage
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🚀 STARTING FULL PHASE 1 PIPELINE")
        self.logger.info("=" * 80)

        start_time = datetime.now()

        # Execute stages sequentially
        results = {}

        # Stage 01
        results["stage01"] = self.process_stage_01(
            subject_ids=subject_ids, skip_existing=skip_existing
        )

        # Stage 02a
        results["stage02a"] = self.process_stage_02a(
            subject_ids=subject_ids, skip_existing=skip_existing
        )

        # Stage 02b
        results["stage02b"] = self.process_stage_02b(
            subject_ids=subject_ids, skip_existing=skip_existing
        )

        total_time = (datetime.now() - start_time).total_seconds()

        self.logger.info("\n" + "=" * 80)
        self.logger.info("✅ PHASE 1 PIPELINE COMPLETE")
        self.logger.info("=" * 80)
        self.logger.info(f"Total Time: {total_time:.1f}s ({total_time/60:.1f} min)")

        return results
