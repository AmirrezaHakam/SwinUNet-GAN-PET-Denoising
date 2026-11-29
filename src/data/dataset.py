"""
PET Dataset for Denoising - UPDATED for Dynamic Augmentation
Reads CSV with NIfTI paths, extracts center slice, resizes to 256x256
"""

import pandas as pd
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Tuple, Optional, Dict
import torchvision.transforms.functional as TF


class PETDataset(Dataset):
    """
    Dataset for PET denoising using CSV with NIfTI file paths

    Supports:
    - Reading NIfTI files from CSV paths
    - Center slice extraction
    - Resizing to 256x256
    - Normalization (minmax/zscore)
    - Dynamic Data augmentation (Synced with YAML)
    """

    def __init__(
        self,
        csv_path: str,
        mode: str = "train",
        image_size: int = 256,
        normalize_method: str = "minmax",
        percentile_range: Tuple[float, float] = (1.0, 99.0),
        augment_config: Optional[Dict] = None,
    ):
        """
        Initialize dataset

        Args:
            csv_path: Path to CSV file with columns [subject_id, input_path, target_path]
            mode: 'train', 'val', or 'test'
            image_size: Target image size (default 256)
            normalize_method: 'minmax' or 'zscore'
            percentile_range: Range for percentile clipping
            augment_config: Dictionary containing augmentation parameters (from YAML)
        """
        self.csv_path = Path(csv_path)
        self.mode = mode
        self.image_size = image_size
        self.normalize_method = normalize_method
        self.percentile_range = percentile_range

        # --- Parse Augmentation Configuration ---
        self.augment_config = augment_config if augment_config is not None else {}

        # Enable augmentation only if config says so AND we are in training mode
        self.augment_enabled = self.augment_config.get("enabled", False) and (
            mode == "train"
        )

        # Extract parameters with defaults
        self.flip_prob = self.augment_config.get("random_flip", 0.5)
        self.max_rotation = self.augment_config.get("random_rotation", 90)

        # Load CSV
        self.df = pd.read_csv(csv_path)

        # Support either stage02 (clean_path/noisy_path) or stage07 (input_path/target_path) schemas
        if "clean_path" in self.df.columns and "noisy_path" in self.df.columns:
            self.input_col = "noisy_path"
            self.target_col = "clean_path"
        elif "input_path" in self.df.columns and "target_path" in self.df.columns:
            self.input_col = "input_path"
            self.target_col = "target_path"
        else:
            raise ValueError(
                "CSV must contain pair columns (input_path/target_path or noisy_path/clean_path)"
            )

        # Verify paths exist
        self._verify_paths()

    def _verify_paths(self):
        """Verify that NIfTI files exist"""
        missing = []
        for idx, row in self.df.iterrows():
            if not Path(row[self.input_col]).exists():
                missing.append(f"Input: {row[self.input_col]}")
            if not Path(row[self.target_col]).exists():
                missing.append(f"Target: {row[self.target_col]}")

        if missing:
            print(f"   ⚠️ Warning: {len(missing)} files not found")
            if len(missing) <= 5:
                for m in missing:
                    print(f"      - {m}")

    def __len__(self) -> int:
        return len(self.df)

    def load_nifti_slice(self, nifti_path: str) -> np.ndarray:
        """
        Load center slice from NIfTI file

        Args:
            nifti_path: Path to .nii or .nii.gz file

        Returns:
            2D numpy array (H, W)
        """
        try:
            img = nib.load(nifti_path)
            data = img.get_fdata()

            # Get center slice (assuming 3D volume)
            if data.ndim == 3:
                center_slice = data.shape[2] // 2
                slice_2d = data[:, :, center_slice]
            elif data.ndim == 2:
                slice_2d = data
            else:
                raise ValueError(f"Unexpected dimensions: {data.shape}")

            return slice_2d.astype(np.float32)

        except Exception as e:
            raise RuntimeError(f"Failed to load {nifti_path}: {e}")

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range

        Args:
            image: Input image array

        Returns:
            Normalized image
        """
        if self.normalize_method == "minmax":
            # Percentile-based clipping
            p_low, p_high = self.percentile_range
            vmin = np.percentile(image, p_low)
            vmax = np.percentile(image, p_high)

            image = np.clip(image, vmin, vmax)

            if vmax > vmin:
                image = (image - vmin) / (vmax - vmin)
            else:
                image = np.zeros_like(image)

        elif self.normalize_method == "zscore":
            mean = np.mean(image)
            std = np.std(image)

            if std > 0:
                image = (image - mean) / std
                # Clip to [-3, 3] and scale to [0, 1]
                image = np.clip(image, -3, 3)
                image = (image + 3) / 6
            else:
                image = np.zeros_like(image)

        return image

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size using bilinear interpolation

        Args:
            image: Input 2D image (H, W)

        Returns:
            Resized image (image_size, image_size)
        """
        # Convert to tensor
        image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # Resize using torchvision
        resized = TF.resize(
            image_tensor,
            size=[self.image_size, self.image_size],
            interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )

        # Convert back to numpy
        resized_np = resized.squeeze().numpy()

        return resized_np

    def augment_image(
        self, input_img: torch.Tensor, target_img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random augmentations (same to both input and target)
        Uses parameters from YAML config.

        Args:
            input_img: Input tensor (1, H, W)
            target_img: Target tensor (1, H, W)

        Returns:
            Augmented input and target tensors
        """
        # 1. Random Horizontal Flip
        if torch.rand(1).item() < self.flip_prob:
            input_img = TF.hflip(input_img)
            target_img = TF.hflip(target_img)

        # 2. Random Vertical Flip (Optional - using same prob)
        if torch.rand(1).item() < self.flip_prob:
            input_img = TF.vflip(input_img)
            target_img = TF.vflip(target_img)

        # 3. Random Rotation
        # Instead of fixed 90/180/270, use a continuous range defined in config
        if self.max_rotation > 0:
            if torch.rand(1).item() < 0.5:  # 50% chance to rotate
                # Generate random angle between -max_rotation and +max_rotation
                angle = float(
                    torch.empty(1)
                    .uniform_(-self.max_rotation, self.max_rotation)
                    .item()
                )

                input_img = TF.rotate(
                    input_img, angle, interpolation=TF.InterpolationMode.BILINEAR
                )
                target_img = TF.rotate(
                    target_img, angle, interpolation=TF.InterpolationMode.BILINEAR
                )

        return input_img, target_img

    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sample

        Args:
            idx: Index

        Returns:
            Dictionary with:
                - input: Low-dose PET (1, H, W)
                - target: Full-dose PET (1, H, W)
                - subject_id: Subject identifier
        """
        row = self.df.iloc[idx]

        # Load NIfTI slices
        input_slice = self.load_nifti_slice(row[self.input_col])
        target_slice = self.load_nifti_slice(row[self.target_col])

        # Normalize
        input_norm = self.normalize_image(input_slice)
        target_norm = self.normalize_image(target_slice)

        # Resize to target size (256x256)
        input_resized = self.resize_image(input_norm)
        target_resized = self.resize_image(target_norm)

        # Convert to tensors (C, H, W)
        input_tensor = torch.from_numpy(input_resized).unsqueeze(0)  # (1, H, W)
        target_tensor = torch.from_numpy(target_resized).unsqueeze(0)

        # Apply augmentation
        if self.augment_enabled:
            input_tensor, target_tensor = self.augment_image(
                input_tensor, target_tensor
            )

        return {
            "input": input_tensor.float(),
            "target": target_tensor.float(),
            "subject_id": row["subject_id"],
        }
