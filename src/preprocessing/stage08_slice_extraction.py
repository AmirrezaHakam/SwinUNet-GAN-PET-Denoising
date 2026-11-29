"""
Stage 08: Synchronized Slice Extraction (FIXED VERSION)
========================================================

🚨 CRITICAL FIX: Master-Slave Synchronization
- Master: Clean slice determines if pair should be saved
- Slave: Noisy slice BLINDLY follows master decision
- Guarantee: num_clean_slices == num_noisy_slices

Author: Senior Medical AI Engineer
Version: 2.0 (Synchronized Pairing)
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


class Stage08_SliceExtraction:
    """
    Synchronized slice extraction with guaranteed Clean-Noisy pairing.

    Key Features:
    - Master-Slave logic (Clean controls both)
    - Zero data leakage (uses Stage 07 splits)
    - Guaranteed 1:1 pairing
    """

    def __init__(
        self,
        base_dir: Path,
        split_dir: Path,
        output_dir: Path,
        slice_axis: int = 2,
        min_nonzero_ratio: float = 0.05,
    ):
        """
        Initialize synchronized slice extractor.

        Parameters
        ----------
        base_dir : Path
            Base processing directory
        split_dir : Path
            Directory containing train/val/test split CSVs
        output_dir : Path
            Output directory for slices
        slice_axis : int
            Axis to slice along (0=Sagittal, 1=Coronal, 2=Axial)
        min_nonzero_ratio : float
            Minimum ratio of non-zero voxels (applies to CLEAN only)
        """
        self.base_dir = Path(base_dir)
        self.split_dir = Path(split_dir)
        self.output_dir = Path(output_dir)
        self.slice_axis = slice_axis
        self.min_nonzero_ratio = min_nonzero_ratio

        # Setup logging
        self._setup_logging()

        # Create output structure
        self._create_output_structure()

        # Metadata storage
        self.metadata = {
            "created": datetime.now().isoformat(),
            "slice_axis": slice_axis,
            "axis_name": ["Sagittal", "Coronal", "Axial"][slice_axis],
            "min_nonzero_ratio": min_nonzero_ratio,
            "slices": {
                "train": {"clean": [], "noisy": []},
                "val": {"clean": [], "noisy": []},
                "test": {"clean": [], "noisy": []},
            },
        }

    def _setup_logging(self):
        """Configure logging system."""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def _create_output_structure(self):
        """Create output directory structure."""
        self.slice_dirs = {}

        for split in ["train", "val", "test"]:
            self.slice_dirs[split] = {
                "clean": self.output_dir / split / "clean",
                "noisy": self.output_dir / split / "noisy",
            }

            for vol_type in ["clean", "noisy"]:
                self.slice_dirs[split][vol_type].mkdir(parents=True, exist_ok=True)

        self.logger.info(f"✅ Output structure created at: {self.output_dir}")

    def load_splits(self) -> Dict[str, pd.DataFrame]:
        """
        Load train/val/test split CSVs from Stage 07.

        Returns
        -------
        dict
            Dictionary containing DataFrames for each split
        """
        splits = {}

        for split in ["train", "val", "test"]:
            csv_path = self.split_dir / f"{split}_split.csv"

            if not csv_path.exists():
                raise FileNotFoundError(
                    f"Split CSV not found: {csv_path}\n"
                    f"Please run Stage 07 first to generate data splits."
                )

            splits[split] = pd.read_csv(csv_path)
            self.logger.info(f"Loaded {split} split: {len(splits[split])} pairs")

        return splits

    def extract_slices_from_volume(
        self, clean_path: Path, noisy_path: Path, subject_id: str, split: str
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Extract synchronized slices from clean and noisy volumes.

        🚨 CRITICAL LOGIC:
        - Check informativeness ONLY on clean slice
        - If clean passes → save BOTH (clean + noisy)
        - If clean fails → discard BOTH

        Parameters
        ----------
        clean_path : Path
            Path to clean NIfTI volume
        noisy_path : Path
            Path to noisy NIfTI volume
        subject_id : str
            Subject identifier
        split : str
            Split name (train/val/test)

        Returns
        -------
        tuple
            (clean_metadata_list, noisy_metadata_list)
        """
        # Load volumes
        clean_img = nib.load(clean_path)
        noisy_img = nib.load(noisy_path)

        clean_data = clean_img.get_fdata()
        noisy_data = noisy_img.get_fdata()

        # Validate matching shapes
        if clean_data.shape != noisy_data.shape:
            raise ValueError(
                f"Shape mismatch for {subject_id}:\n"
                f"  Clean: {clean_data.shape}\n"
                f"  Noisy: {noisy_data.shape}"
            )

        # Get number of slices along specified axis
        num_slices = clean_data.shape[self.slice_axis]

        clean_metadata = []
        noisy_metadata = []

        # ═══════════════════════════════════════════════════════════════════
        # SYNCHRONIZED EXTRACTION LOOP
        # ═══════════════════════════════════════════════════════════════════

        for slice_idx in range(num_slices):
            # Extract slice pair
            if self.slice_axis == 0:  # Sagittal
                clean_slice = clean_data[slice_idx, :, :]
                noisy_slice = noisy_data[slice_idx, :, :]
            elif self.slice_axis == 1:  # Coronal
                clean_slice = clean_data[:, slice_idx, :]
                noisy_slice = noisy_data[:, slice_idx, :]
            else:  # Axial (default)
                clean_slice = clean_data[:, :, slice_idx]
                noisy_slice = noisy_data[:, :, slice_idx]

            # ───────────────────────────────────────────────────────────────
            # MASTER CHECK: Evaluate informativeness on CLEAN ONLY
            # ───────────────────────────────────────────────────────────────

            nonzero_count = np.count_nonzero(clean_slice)
            total_voxels = clean_slice.size
            nonzero_ratio = nonzero_count / total_voxels

            # Decision: Save pair if clean slice is informative
            if nonzero_ratio >= self.min_nonzero_ratio:
                # Generate filenames
                slice_filename = f"{subject_id}_slice{slice_idx:03d}.npy"

                clean_save_path = self.slice_dirs[split]["clean"] / slice_filename
                noisy_save_path = self.slice_dirs[split]["noisy"] / slice_filename

                # Save both slices
                np.save(clean_save_path, clean_slice)
                np.save(noisy_save_path, noisy_slice)

                # Record metadata for clean
                clean_metadata.append(
                    {
                        "subject_id": subject_id,
                        "slice_index": slice_idx,
                        "slice_filename": slice_filename,
                        "slice_path": str(clean_save_path),
                        "shape": clean_slice.shape,
                        "mean_intensity": float(np.mean(clean_slice)),
                        "nonzero_ratio": float(nonzero_ratio),
                        "split": split,
                        "volume_type": "clean",
                    }
                )

                # Record metadata for noisy (SAME index and filename)
                noisy_metadata.append(
                    {
                        "subject_id": subject_id,
                        "slice_index": slice_idx,
                        "slice_filename": slice_filename,
                        "slice_path": str(noisy_save_path),
                        "shape": noisy_slice.shape,
                        "mean_intensity": float(np.mean(noisy_slice)),
                        "nonzero_ratio": float(
                            np.count_nonzero(noisy_slice) / total_voxels
                        ),
                        "split": split,
                        "volume_type": "noisy",
                    }
                )
            # else: Both slices discarded (no save, no metadata)

        # ═══════════════════════════════════════════════════════════════════
        # SAFETY CHECK: Ensure perfect pairing
        # ═══════════════════════════════════════════════════════════════════

        assert len(clean_metadata) == len(noisy_metadata), (
            f"CRITICAL ERROR: Pairing mismatch for {subject_id}!\n"
            f"  Clean slices: {len(clean_metadata)}\n"
            f"  Noisy slices: {len(noisy_metadata)}"
        )

        self.logger.info(
            f"✅ {subject_id}: {len(clean_metadata)} synchronized pairs extracted"
        )

        return clean_metadata, noisy_metadata

    def process_split(self, split_name: str, split_df: pd.DataFrame) -> Dict:
        """
        Process all subjects in a split.

        Parameters
        ----------
        split_name : str
            Name of split (train/val/test)
        split_df : pd.DataFrame
            DataFrame containing clean/noisy path pairs

        Returns
        -------
        dict
            Processing statistics
        """
        self.logger.info("=" * 70)
        self.logger.info(
            f"Processing {split_name.upper()} split ({len(split_df)} subjects)"
        )
        self.logger.info("=" * 70)

        total_clean_slices = 0
        total_noisy_slices = 0

        for idx, row in tqdm(split_df.iterrows(), total=len(split_df), desc=split_name):
            subject_id = row["subject_id"]
            clean_path = Path(row["clean_path"])
            noisy_path = Path(row["noisy_path"])

            # Validate paths
            if not clean_path.exists():
                self.logger.warning(f"⚠️ Clean file missing: {clean_path}")
                continue

            if not noisy_path.exists():
                self.logger.warning(f"⚠️ Noisy file missing: {noisy_path}")
                continue

            # Extract synchronized slices
            try:
                clean_meta, noisy_meta = self.extract_slices_from_volume(
                    clean_path=clean_path,
                    noisy_path=noisy_path,
                    subject_id=subject_id,
                    split=split_name,
                )

                # Store metadata
                self.metadata["slices"][split_name]["clean"].extend(clean_meta)
                self.metadata["slices"][split_name]["noisy"].extend(noisy_meta)

                total_clean_slices += len(clean_meta)
                total_noisy_slices += len(noisy_meta)

            except Exception as e:
                self.logger.error(f"❌ Failed to process {subject_id}: {e}")

        # Final safety check for split
        assert total_clean_slices == total_noisy_slices, (
            f"CRITICAL ERROR: Split {split_name} pairing mismatch!\n"
            f"  Clean: {total_clean_slices}\n"
            f"  Noisy: {total_noisy_slices}"
        )

        stats = {
            "volumes_processed": len(split_df),
            "slices_extracted": total_clean_slices,
            "avg_slices_per_volume": (
                total_clean_slices / len(split_df) if len(split_df) > 0 else 0
            ),
        }

        self.logger.info(f"✅ {split_name}: {total_clean_slices} synchronized pairs")

        return stats

    def execute(self) -> Dict:
        """
        Execute complete slice extraction pipeline.

        Returns
        -------
        dict
            Complete processing results
        """
        start_time = datetime.now()

        self.logger.info("\n" + "=" * 70)
        self.logger.info("🍕 STAGE 08: SYNCHRONIZED SLICE EXTRACTION")
        self.logger.info("=" * 70)

        # Load splits
        splits = self.load_splits()

        # Process each split
        statistics = {}

        for split_name in ["train", "val", "test"]:
            statistics[split_name] = self.process_split(
                split_name=split_name, split_df=splits[split_name]
            )

        # Calculate totals
        total_volumes = sum(s["volumes_processed"] for s in statistics.values())
        total_slices = sum(s["slices_extracted"] for s in statistics.values())

        # Add to metadata
        self.metadata["total_slices"] = total_slices
        self.metadata["statistics"] = statistics

        # Save metadata
        metadata_path = self.output_dir / "slice_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2)

        self.logger.info(f"💾 Metadata saved: {metadata_path}")

        # Generate visualization
        self._generate_visualization(statistics)

        elapsed = (datetime.now() - start_time).total_seconds()

        results = {
            "total_volumes": total_volumes,
            "total_slices": total_slices,
            "statistics": statistics,
            "execution_time": elapsed,
        }

        self.logger.info("\n" + "=" * 70)
        self.logger.info("✅ SLICE EXTRACTION COMPLETE")
        self.logger.info("=" * 70)
        self.logger.info(f"Total Volumes: {total_volumes:,}")
        self.logger.info(f"Total Slices:  {total_slices:,}")
        self.logger.info(f"Execution Time: {elapsed:.2f}s")

        return results

    def _generate_visualization(self, statistics: Dict):
        """Generate distribution visualization."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        splits = ["train", "val", "test"]
        colors = ["#2ecc71", "#3498db", "#e74c3c"]

        # Plot 1: Volume counts
        volumes = [statistics[s]["volumes_processed"] for s in splits]
        axes[0].bar(splits, volumes, color=colors, alpha=0.8, edgecolor="black")
        axes[0].set_ylabel("Number of Volumes", fontweight="bold")
        axes[0].set_title("Volume Distribution", fontweight="bold")
        axes[0].grid(axis="y", alpha=0.3)

        for i, v in enumerate(volumes):
            axes[0].text(i, v, f"{v}", ha="center", va="bottom", fontweight="bold")

        # Plot 2: Slice counts
        slices = [statistics[s]["slices_extracted"] for s in splits]
        axes[1].bar(splits, slices, color=colors, alpha=0.8, edgecolor="black")
        axes[1].set_ylabel("Number of Slices", fontweight="bold")
        axes[1].set_title("Synchronized Slice Pairs", fontweight="bold")
        axes[1].grid(axis="y", alpha=0.3)

        for i, v in enumerate(slices):
            axes[1].text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")

        plt.suptitle(
            "Stage 08: Slice Extraction Statistics",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()

        viz_path = self.output_dir / "slice_distribution.png"
        plt.savefig(viz_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"📊 Visualization saved: {viz_path}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION (for testing)
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 08: 2D axial slice extraction")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data/processed"),
        help="Base directory for processed PET data",
    )
    args = parser.parse_args()

    split_dir = args.base_dir / "stage07_dataset_splits"
    output_dir = args.base_dir / "stage08_slice_extraction" / "slices"

    processor = Stage08_SliceExtraction(
        base_dir=args.base_dir,
        split_dir=split_dir,
        output_dir=output_dir,
        slice_axis=2,
        min_nonzero_ratio=0.05,
    )
    processor.execute()
