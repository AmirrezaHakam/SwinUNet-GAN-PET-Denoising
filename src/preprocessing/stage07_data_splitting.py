"""
═══════════════════════════════════════════════════════════════════════
Stage 07: Dataset Splitting (Subject-wise)
═══════════════════════════════════════════════════════════════════════
Purpose: Split paired Clean-Noisy datasets into Train/Val/Test sets
         while preventing data leakage (all scans of a subject stay together)

Author: [Amirreza Hakam]
Date: 2025-12-26
═══════════════════════════════════════════════════════════════════════
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class Stage07_DataSplitting:
    """
    Subject-wise dataset splitting with data leakage prevention
    """

    def __init__(
        self,
        base_dir: Path,
        clean_dir: str = "stage05_intensity_normalized",
        noisy_dir: str = "stage06_simulated_noise/DRF20",
        train_ratio: float = 0.80,
        val_ratio: float = 0.10,
        test_ratio: float = 0.10,
        random_seed: int = 42
    ):
        """
        Initialize dataset splitter

        Parameters:
        -----------
        base_dir : Path
            Base directory containing processed data
        clean_dir : str
            Subdirectory containing clean ground truth images
        noisy_dir : str
            Subdirectory containing noisy input images
        train_ratio : float
            Proportion for training set (default: 0.80)
        val_ratio : float
            Proportion for validation set (default: 0.10)
        test_ratio : float
            Proportion for test set (default: 0.10)
        random_seed : int
            Random seed for reproducibility (default: 42)
        """

        self.base_dir = Path(base_dir)
        self.clean_dir = self.base_dir / clean_dir
        self.noisy_dir = self.base_dir / noisy_dir

        # Split ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Split ratios must sum to 1.0"

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

        # Output directory
        self.output_dir = self.base_dir / "stage07_dataset_splits"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Report directory
        self.report_dir = self.base_dir.parent / "reports"
        self.report_dir.mkdir(exist_ok=True, parents=True)

        logger.info("=" * 70)
        logger.info("Stage 07: Dataset Splitting Initialized")
        logger.info("=" * 70)
        logger.info(f"Clean Dir:  {self.clean_dir}")
        logger.info(f"Noisy Dir:  {self.noisy_dir}")
        logger.info(f"Output Dir: {self.output_dir}")
        logger.info(f"Split Ratios: Train={train_ratio}, Val={val_ratio}, Test={test_ratio}")
        logger.info(f"Random Seed: {random_seed}")
        logger.info("=" * 70)

        np.random.seed(random_seed)


    def extract_subject_id(self, filename: str) -> str:
        """
        Extract SubjectID from filename

        Expected format: {SubjectID}_{Date}_{Suffix}.nii.gz
        Example: 002_S_0729_2010-07-29_normalized.nii.gz → 002_S_0729

        Parameters:
        -----------
        filename : str
            Filename to parse

        Returns:
        --------
        str : SubjectID
        """

        # Remove extensions
        stem = filename.replace('.nii.gz', '').replace('.nii', '')

        # Split by underscore
        parts = stem.split('_')

        # SubjectID format: XXX_S_XXXX (3 parts)
        if len(parts) >= 3:
            subject_id = f"{parts[0]}_S_{parts[2]}"
            return subject_id
        else:
            logger.warning(f"Could not parse SubjectID from: {filename}")
            return stem


    def find_paired_files(self) -> List[Dict[str, str]]:
        """
        Find all valid (Clean, Noisy) file pairs

        Returns:
        --------
        List[Dict] : List of paired file information
        """

        logger.info("🔍 Scanning for paired Clean-Noisy files...")

        # Find all clean files
        clean_files = sorted(self.clean_dir.glob("*_intensity_normalized.nii.gz"))
        logger.info(f"   Found {len(clean_files)} clean files")

        # Find all noisy files
        noisy_files = sorted(self.noisy_dir.glob("*_normalized_DRF20.nii.gz"))
        logger.info(f"   Found {len(noisy_files)} noisy files")

        # Build mapping
        paired_data = []
        missing_pairs = []

        for clean_file in clean_files:
            # Expected noisy filename
            # Clean: {subject}_intensity_normalized.nii.gz
            # Noisy: {subject}_normalized_DRF20.nii.gz

            clean_stem = clean_file.stem.replace('.nii', '').replace('_intensity_normalized', '')
            noisy_filename = f"{clean_stem}_normalized_DRF20.nii.gz"
            noisy_file = self.noisy_dir / noisy_filename

            if noisy_file.exists():
                subject_id = self.extract_subject_id(clean_file.name)

                paired_data.append({
                    'subject_id': subject_id,
                    'clean_path': str(clean_file),
                    'noisy_path': str(noisy_file),
                    'clean_filename': clean_file.name,
                    'noisy_filename': noisy_file.name
                })
            else:
                missing_pairs.append(clean_file.name)

        logger.info(f"✓ Found {len(paired_data)} valid pairs")

        if missing_pairs:
            logger.warning(f"⚠️  {len(missing_pairs)} clean files have no noisy counterpart")
            for missing in missing_pairs[:5]:  # Show first 5
                logger.warning(f"   Missing pair for: {missing}")

        return paired_data


    def split_by_subject(self, paired_data: List[Dict]) -> Dict[str, pd.DataFrame]:
        """
        Split dataset subject-wise into Train/Val/Test

        Parameters:
        -----------
        paired_data : List[Dict]
            List of paired file information

        Returns:
        --------
        Dict[str, pd.DataFrame] : DataFrames for each split
        """

        logger.info("=" * 70)
        logger.info("🔀 Performing Subject-wise Split")
        logger.info("=" * 70)

        # Convert to DataFrame
        df = pd.DataFrame(paired_data)

        # Get unique subjects
        unique_subjects = df['subject_id'].unique()
        n_subjects = len(unique_subjects)

        logger.info(f"Total unique subjects: {n_subjects}")
        logger.info(f"Total scan pairs: {len(df)}")

        # Count scans per subject
        subject_counts = df.groupby('subject_id').size()
        logger.info(f"Scans per subject: min={subject_counts.min()}, "
                   f"max={subject_counts.max()}, mean={subject_counts.mean():.2f}")

        # Create dummy target for GroupShuffleSplit
        y_dummy = np.zeros(len(df))
        groups = df['subject_id'].values

        # First split: Train vs (Val + Test)
        test_val_size = self.val_ratio + self.test_ratio

        gss_train = GroupShuffleSplit(
            n_splits=1,
            test_size=test_val_size,
            random_state=self.random_seed
        )

        train_idx, val_test_idx = next(gss_train.split(df, y_dummy, groups))

        df_train = df.iloc[train_idx].copy()
        df_val_test = df.iloc[val_test_idx].copy()

        # Second split: Val vs Test
        val_ratio_adjusted = self.val_ratio / test_val_size

        y_dummy_val_test = np.zeros(len(df_val_test))
        groups_val_test = df_val_test['subject_id'].values

        gss_val = GroupShuffleSplit(
            n_splits=1,
            test_size=(1 - val_ratio_adjusted),
            random_state=self.random_seed
        )

        val_idx, test_idx = next(gss_val.split(df_val_test, y_dummy_val_test, groups_val_test))

        df_val = df_val_test.iloc[val_idx].copy()
        df_test = df_val_test.iloc[test_idx].copy()

        # Add split labels
        df_train['split'] = 'train'
        df_val['split'] = 'val'
        df_test['split'] = 'test'

        # Log summary
        logger.info("\n" + "=" * 70)
        logger.info("📊 SPLIT SUMMARY")
        logger.info("=" * 70)

        for split_name, split_df in [('Train', df_train), ('Val', df_val), ('Test', df_test)]:
            n_subjects_split = split_df['subject_id'].nunique()
            n_scans = len(split_df)
            subject_pct = 100 * n_subjects_split / n_subjects
            scan_pct = 100 * n_scans / len(df)

            logger.info(f"{split_name:5s}: {n_subjects_split:3d} subjects ({subject_pct:5.1f}%) | "
                       f"{n_scans:4d} scans ({scan_pct:5.1f}%)")

        logger.info("=" * 70)

        # Verify no subject overlap
        self._verify_no_leakage(df_train, df_val, df_test)

        return {
            'train': df_train,
            'val': df_val,
            'test': df_test
        }


    def _verify_no_leakage(self, df_train: pd.DataFrame,
                          df_val: pd.DataFrame,
                          df_test: pd.DataFrame):
        """
        Verify that no subject appears in multiple splits
        """

        subjects_train = set(df_train['subject_id'].unique())
        subjects_val = set(df_val['subject_id'].unique())
        subjects_test = set(df_test['subject_id'].unique())

        # Check for overlaps
        overlap_train_val = subjects_train & subjects_val
        overlap_train_test = subjects_train & subjects_test
        overlap_val_test = subjects_val & subjects_test

        if overlap_train_val or overlap_train_test or overlap_val_test:
            logger.error("❌ DATA LEAKAGE DETECTED!")

            if overlap_train_val:
                logger.error(f"   Train-Val overlap: {overlap_train_val}")
            if overlap_train_test:
                logger.error(f"   Train-Test overlap: {overlap_train_test}")
            if overlap_val_test:
                logger.error(f"   Val-Test overlap: {overlap_val_test}")

            raise ValueError("Data leakage detected! Same subject in multiple splits.")
        else:
            logger.info("✅ No data leakage: All subjects are in exactly one split")


    def save_splits(self, splits: Dict[str, pd.DataFrame]):
        """
        Save split information to files

        Parameters:
        -----------
        splits : Dict[str, pd.DataFrame]
            Dictionary containing train/val/test DataFrames
        """

        logger.info("=" * 70)
        logger.info("💾 Saving Split Files")
        logger.info("=" * 70)

        # Save individual CSV files
        for split_name, df in splits.items():
            csv_file = self.output_dir / f"{split_name}_split.csv"
            df.to_csv(csv_file, index=False)
            logger.info(f"✓ Saved: {csv_file}")

        # Save combined JSON
        combined_data = {
            'metadata': {
                'creation_date': datetime.now().isoformat(),
                'random_seed': self.random_seed,
                'split_ratios': {
                    'train': self.train_ratio,
                    'val': self.val_ratio,
                    'test': self.test_ratio
                },
                'total_subjects': sum(df['subject_id'].nunique() for df in splits.values()),
                'total_scans': sum(len(df) for df in splits.values())
            },
            'splits': {
                split_name: {
                    'n_subjects': int(df['subject_id'].nunique()),
                    'n_scans': int(len(df)),
                    'subjects': df['subject_id'].unique().tolist(),
                    'files': df[['subject_id', 'clean_path', 'noisy_path']].to_dict('records')
                }
                for split_name, df in splits.items()
            }
        }

        json_file = self.output_dir / "dataset_splits.json"
        with open(json_file, 'w') as f:
            json.dump(combined_data, f, indent=2)

        logger.info(f"✓ Saved: {json_file}")
        logger.info("=" * 70)


    def plot_split_distribution(self, splits: Dict[str, pd.DataFrame]):
        """
        Create visualization of dataset splits
        """

        logger.info("🎨 Generating split distribution plot...")

        # Prepare data
        split_stats = []
        for split_name, df in splits.items():
            split_stats.append({
                'Split': split_name.capitalize(),
                'Subjects': df['subject_id'].nunique(),
                'Scans': len(df)
            })

        df_stats = pd.DataFrame(split_stats)

        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Green, Orange, Red

        # Plot 1: Subject counts
        axes[0].bar(
            df_stats['Split'],
            df_stats['Subjects'],
            color=colors,
            edgecolor='black',
            linewidth=1.5,
        )
        axes[0].set_ylabel('Number of Subjects', fontsize=12, fontweight='bold')
        axes[0].set_title('📊 Subject Distribution Across Splits', fontsize=14, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (split, count) in enumerate(zip(df_stats['Split'], df_stats['Subjects'])):
            axes[0].text(i, count + 2, str(count), ha='center', fontweight='bold', fontsize=11)

        # Plot 2: Scan counts
        axes[1].bar(
            df_stats['Split'],
            df_stats['Scans'],
            color=colors,
            edgecolor='black',
            linewidth=1.5,
        )
        axes[1].set_ylabel('Number of Scans', fontsize=12, fontweight='bold')
        axes[1].set_title('📊 Scan Distribution Across Splits', fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (split, count) in enumerate(zip(df_stats['Split'], df_stats['Scans'])):
            axes[1].text(i, count + 5, str(count), ha='center', fontweight='bold', fontsize=11)

        plt.suptitle('🔀 Dataset Split Distribution (Subject-wise)',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        # Save figure
        plot_file = self.report_dir / "stage07_split_distribution.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Plot saved: {plot_file}")

        plt.show()


    def run(self):
        """
        Execute complete dataset splitting pipeline

        Returns:
        --------
        Dict[str, pd.DataFrame] : Dictionary containing train/val/test splits
        """

        start_time = datetime.now()

        try:
            # Step 1: Find paired files
            paired_data = self.find_paired_files()

            if len(paired_data) == 0:
                raise ValueError("No valid (Clean, Noisy) pairs found!")

            # Step 2: Perform subject-wise split
            splits = self.split_by_subject(paired_data)

            # Step 3: Save results
            self.save_splits(splits)

            # Step 4: Generate visualization
            self.plot_split_distribution(splits)

            # Final summary
            elapsed = (datetime.now() - start_time).total_seconds()

            logger.info("\n" + "=" * 70)
            logger.info("🎉 STAGE 07 COMPLETE")
            logger.info("=" * 70)
            logger.info(f"⏱️  Total time: {elapsed:.2f}s")
            logger.info(f"✅ Dataset successfully split (Subject-wise, No Leakage)")
            logger.info(f"📂 Output saved to: {self.output_dir}")
            logger.info("=" * 70)

            return splits

        except Exception as e:
            logger.error(f"❌ Stage 07 failed: {str(e)}")
            raise


# ═══════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 07: Subject-wise dataset split")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data/processed"),
        help="Base directory for processed PET data",
    )
    args = parser.parse_args()

    splitter = Stage07_DataSplitting(
        base_dir=args.base_dir,
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
        random_seed=42,
    )
    splitter.run()
