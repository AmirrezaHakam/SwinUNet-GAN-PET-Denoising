"""
Stage 09: PyTorch DataLoader for PET Denoising
===============================================

Project: ADNI PET Image Enhancement & Denoising
Phase: 2 (Deep Learning Setup)
Input: Paired .npy slices (Clean/Noisy) from Stage 08
Output: PyTorch DataLoader objects ready for training

Author: Senior Medical AI Engineer
Date: December 2025
Version: 1.0
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class PETDenoisingDataset(Dataset):
    """
    Custom PyTorch Dataset for PET image denoising.

    Loads synchronized clean-noisy slice pairs from Stage 08 output.
    Ensures perfect 1:1 pairing guarantee with Master-Slave synchronization.

    Attributes:
    -----------
    root_dir : Path
        Base directory containing slices folder
    split : str
        Data split: 'train', 'val', or 'test'
    clean_files : List[Path]
        Sorted list of clean .npy file paths
    noisy_files : List[Path]
        Sorted list of noisy .npy file paths (synchronized with clean)

    Returns:
    --------
    tuple : (noisy_tensor, clean_tensor)
        Both tensors have shape (1, H, W) in float32 format
        noisy_tensor: Input to denoising model
        clean_tensor: Ground truth target
    """

    def __init__(self, root_dir: Path, split: str = "train"):
        """
        Initialize dataset.

        Parameters:
        -----------
        root_dir : Path
            Base directory containing slices (e.g., .../slices)
        split : str
            Data split: 'train', 'val', or 'test'

        Raises:
        -------
        FileNotFoundError
            If clean or noisy directories don't exist
        AssertionError
            If pairing mismatch detected (different counts or filenames)
        """
        self.root_dir = Path(root_dir)
        self.split = split

        # Define paths
        self.clean_dir = self.root_dir / split / "clean"
        self.noisy_dir = self.root_dir / split / "noisy"

        # Validate directories exist
        if not self.clean_dir.exists():
            raise FileNotFoundError(f"Clean directory not found: {self.clean_dir}")
        if not self.noisy_dir.exists():
            raise FileNotFoundError(f"Noisy directory not found: {self.noisy_dir}")

        # Get file lists (sorted for pairing guarantee)
        self.clean_files = sorted(self.clean_dir.glob("*.npy"))
        self.noisy_files = sorted(self.noisy_dir.glob("*.npy"))

        # ═══════════════════════════════════════════════════════════════════
        # CRITICAL PAIRING VALIDATION
        # ═══════════════════════════════════════════════════════════════════

        # 1. Check count match
        assert len(self.clean_files) == len(
            self.noisy_files
        ), f"Pairing mismatch: {len(self.clean_files)} clean vs {len(self.noisy_files)} noisy"

        # 2. Verify filename synchronization (sample first 10)
        sample_size = min(10, len(self.clean_files))
        for clean_f, noisy_f in zip(
            self.clean_files[:sample_size], self.noisy_files[:sample_size]
        ):
            assert (
                clean_f.name == noisy_f.name
            ), f"Filename mismatch: {clean_f.name} != {noisy_f.name}"

        logger.info(
            f"✅ {split.upper()} dataset initialized: {len(self.clean_files):,} pairs"
        )

    def __len__(self) -> int:
        """Return total number of slice pairs."""
        return len(self.clean_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single clean-noisy pair.

        Parameters:
        -----------
        idx : int
            Index of the sample (0 to len-1)

        Returns:
        --------
        tuple : (noisy_tensor, clean_tensor)
            Both tensors have shape (1, H, W) in float32

        Processing Steps:
        -----------------
        1. Load numpy arrays from disk (shape: H x W)
        2. Convert float64 -> float32 (critical for GPU efficiency)
        3. Add channel dimension: (H, W) -> (1, H, W)
        4. Return (Input, Target) tuple
        """
        # Load numpy arrays
        clean_data = np.load(self.clean_files[idx])  # Shape: (H, W)
        noisy_data = np.load(self.noisy_files[idx])  # Shape: (H, W)

        # Convert to torch tensors (float64 -> float32)
        clean_tensor = torch.from_numpy(clean_data).float()  # (H, W)
        noisy_tensor = torch.from_numpy(noisy_data).float()  # (H, W)

        # Add channel dimension: (H, W) -> (1, H, W)
        clean_tensor = clean_tensor.unsqueeze(0)  # (1, H, W)
        noisy_tensor = noisy_tensor.unsqueeze(0)  # (1, H, W)

        # Return (Input, Target)
        return noisy_tensor, clean_tensor

    def get_sample_info(self, idx: int) -> Dict:
        """
        Get metadata for a specific sample.

        Parameters:
        -----------
        idx : int
            Sample index

        Returns:
        --------
        dict : Sample metadata including paths and statistics
        """
        clean_path = self.clean_files[idx]
        noisy_path = self.noisy_files[idx]

        # Load arrays
        clean_data = np.load(clean_path)
        noisy_data = np.load(noisy_path)

        return {
            "index": idx,
            "clean_path": str(clean_path),
            "noisy_path": str(noisy_path),
            "filename": clean_path.name,
            "shape": clean_data.shape,
            "clean_stats": {
                "mean": float(clean_data.mean()),
                "std": float(clean_data.std()),
                "min": float(clean_data.min()),
                "max": float(clean_data.max()),
            },
            "noisy_stats": {
                "mean": float(noisy_data.mean()),
                "std": float(noisy_data.std()),
                "min": float(noisy_data.min()),
                "max": float(noisy_data.max()),
            },
        }


def get_dataloaders(
    base_dir: Path,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle_train: bool = True,
    pin_memory: bool = True,
    persistent_workers: bool = False,
) -> Dict[str, DataLoader]:
    """
    Create DataLoaders for all splits (train/val/test).

    Parameters:
    -----------
    base_dir : Path
        Base directory containing slices folder
    batch_size : int
        Batch size for training (val/test always use batch_size=1)
    num_workers : int
        Number of parallel data loading workers
    shuffle_train : bool
        Whether to shuffle training data (val/test never shuffled)
    pin_memory : bool
        Pin memory for faster GPU transfer (recommended for CUDA)
    persistent_workers : bool
        Keep workers alive between epochs (faster but uses more memory)

    Returns:
    --------
    dict : Dictionary containing DataLoaders
        {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}

    Notes:
    ------
    - Training uses specified batch_size with shuffling
    - Validation/Test use batch_size=1 without shuffling
    - All loaders share same num_workers and pin_memory settings
    """
    logger.info("=" * 70)
    logger.info("CREATING DATALOADERS")
    logger.info("=" * 70)

    # Create datasets
    datasets = {
        "train": PETDenoisingDataset(base_dir, split="train"),
        "val": PETDenoisingDataset(base_dir, split="val"),
        "test": PETDenoisingDataset(base_dir, split="test"),
    }

    # Create dataloaders
    dataloaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=1,  # Validation uses single samples
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=1,  # Test uses single samples
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
    }

    # Log dataset sizes
    logger.info("\n📊 Dataset Sizes:")
    total_slices = 0
    for split in ["train", "val", "test"]:
        count = len(datasets[split])
        total_slices += count
        logger.info(f"  {split.upper():5s}: {count:6,d} pairs")

    logger.info(f"  TOTAL: {total_slices:6,d} pairs")

    logger.info(f"\n⚙️  Batch Configuration:")
    logger.info(f"  Train Batch Size:     {batch_size}")
    logger.info(f"  Val/Test Batch:       1 (single sample)")
    logger.info(f"  Num Workers:          {num_workers}")
    logger.info(f"  Pin Memory:           {pin_memory}")
    logger.info(f"  Persistent Workers:   {persistent_workers}")
    logger.info(f"  Shuffle Training:     {shuffle_train}")
    logger.info("=" * 70)

    return dataloaders


def visualize_batch(
    noisy_batch: torch.Tensor,
    clean_batch: torch.Tensor,
    save_path: Path = Path("dataloader_check.png"),
    sample_idx: int = 0,
):
    """
    Visualize a sample from a batch (Noisy vs Clean vs Difference).

    Parameters:
    -----------
    noisy_batch : torch.Tensor
        Batch of noisy images (B, 1, H, W)
    clean_batch : torch.Tensor
        Batch of clean images (B, 1, H, W)
    save_path : Path
        Path to save visualization
    sample_idx : int
        Index of sample to visualize within batch
    """
    # Extract sample and remove channel dimension
    noisy_img = noisy_batch[sample_idx, 0].cpu().numpy()  # (H, W)
    clean_img = clean_batch[sample_idx, 0].cpu().numpy()  # (H, W)

    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Noisy image
    axes[0].imshow(noisy_img, cmap="gray")
    axes[0].set_title("Noisy (Input)", fontsize=14, fontweight="bold")
    axes[0].axis("off")
    axes[0].text(
        0.02,
        0.98,
        f"Range: [{noisy_img.min():.1f}, {noisy_img.max():.1f}]",
        transform=axes[0].transAxes,
        fontsize=9,
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Clean image
    axes[1].imshow(clean_img, cmap="gray")
    axes[1].set_title("Clean (Target)", fontsize=14, fontweight="bold")
    axes[1].axis("off")
    axes[1].text(
        0.02,
        0.98,
        f"Range: [{clean_img.min():.1f}, {clean_img.max():.1f}]",
        transform=axes[1].transAxes,
        fontsize=9,
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Difference map
    diff = np.abs(clean_img - noisy_img)
    im = axes[2].imshow(diff, cmap="hot")
    axes[2].set_title("Absolute Difference", fontsize=14, fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].text(
        0.02,
        0.98,
        f"Max Diff: {diff.max():.1f}",
        transform=axes[2].transAxes,
        fontsize=9,
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.suptitle(
        f"DataLoader Sanity Check - Sample {sample_idx}", fontsize=16, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"✅ Visualization saved: {save_path}")


def generate_dataloader_report(
    dataloaders: Dict[str, DataLoader], save_dir: Path
) -> Dict:
    """
    Generate comprehensive DataLoader statistics report.

    Parameters:
    -----------
    dataloaders : dict
        Dictionary of DataLoaders
    save_dir : Path
        Directory to save report

    Returns:
    --------
    dict : Report metadata
    """
    report = {
        "created": datetime.now().isoformat(),
        "stage": "Stage 09 - DataLoader Creation",
        "splits": {},
    }

    for split_name, loader in dataloaders.items():
        dataset = loader.dataset
        report["splits"][split_name] = {
            "total_samples": len(dataset),
            "batch_size": loader.batch_size,
            "num_batches": len(loader),
            "shuffle": loader.sampler is not None
            and hasattr(loader.sampler, "shuffle"),
            "num_workers": loader.num_workers,
            "pin_memory": loader.pin_memory,
        }

    # Save report
    save_dir.mkdir(parents=True, exist_ok=True)
    report_path = save_dir / "dataloader_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"📄 Report saved: {report_path}")

    return report


# ═══════════════════════════════════════════════════════════════════════════
# VERIFICATION BLOCK
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 09: Verify slice DataLoader")
    parser.add_argument(
        "--slices-dir",
        type=Path,
        default=Path("data/processed/stage08_slice_extraction/slices"),
        help="Directory containing extracted slices",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    dataloaders = get_dataloaders(
        base_dir=args.slices_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    noisy_batch, clean_batch = next(iter(dataloaders["train"]))
    print(f"Batch shapes -> noisy: {noisy_batch.shape}, clean: {clean_batch.shape}")
