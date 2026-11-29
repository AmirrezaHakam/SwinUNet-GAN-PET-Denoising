"""Baseline comparison utilities for PET denoising."""

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.dataset import PETDataset
from src.models.swin_unet import SwinUNet


# ============================================
# Baseline A: Gaussian Filter
# ============================================
class GaussianFilterBaseline:
    """Traditional Gaussian smoothing baseline"""

    def __init__(self, sigma: float = 1.0):
        """
        Args:
            sigma: Standard deviation for Gaussian kernel
        """
        self.sigma = sigma
        self.name = f"Gaussian_σ={sigma}"

    def denoise(self, noisy_image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian filter

        Args:
            noisy_image: Noisy input (H, W) or (1, H, W)

        Returns:
            Denoised image (same shape as input)
        """
        if noisy_image.ndim == 3:
            # (1, H, W) -> (H, W)
            noisy_image = noisy_image.squeeze(0)

        denoised = gaussian_filter(noisy_image, sigma=self.sigma)

        return denoised


# ============================================
# Baseline B: Vanilla U-Net (Compact)
# ============================================
class ConvBlock(nn.Module):
    """Basic convolutional block"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class VanillaUNet(nn.Module):
    """
    Lightweight Vanilla U-Net for baseline comparison

    Architecture:
        - 4 encoder levels: [64, 128, 256, 512]
        - 4 decoder levels: [512, 256, 128, 64]
        - Skip connections
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = ConvBlock(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        # Output
        self.out = nn.Conv2d(64, out_channels, 1)

        # Pooling
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool(enc4))

        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)

        # Output
        out = self.out(dec1)

        return out


# ============================================
# Baseline Evaluator
# ============================================
class BaselineEvaluator:
    """Evaluate all baselines on test set"""

    def __init__(
        self,
        metadata_path: str,
        swin_checkpoint: str = None,
        output_dir: str = "experiments/baselines",
        device: str = "cuda",
    ):
        """
        Args:
            metadata_path: Path to slice_metadata.json
            swin_checkpoint: Path to trained Swin-UNet checkpoint (optional)
            output_dir: Directory to save results
            device: Device for inference
        """
        self.metadata_path = Path(metadata_path)
        self.swin_checkpoint = Path(swin_checkpoint) if swin_checkpoint else None
        self.output_dir = Path(output_dir)
        self.device = torch.device(
            device if device == "cuda" and torch.cuda.is_available() else "cpu"
        )

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)

        print(f"🔬 Baseline Comparison - Phase 2")
        print(f"{'=' * 70}")
        print(f"📊 Metadata: {self.metadata_path}")
        print(f"💾 Output: {self.output_dir}")
        print(f"🔧 Device: {self.device}")
        print(f"{'=' * 70}\n")

        # Setup data
        self.test_loader = self._setup_data()

        # Initialize baselines
        self.baselines = self._initialize_baselines()

    def _setup_data(self) -> DataLoader:
        """Setup test data loader"""
        print("📊 Loading test data...")

        test_dataset = PETDataset(
            metadata_path=str(self.metadata_path),
            split="test",
            normalize_method="minmax",
            percentile_range=(1.0, 99.0),
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        print(f"   ✓ Test samples: {len(test_dataset)}\n")

        return test_loader

    def _initialize_baselines(self) -> Dict:
        """Initialize all baseline methods"""
        print("🏗️ Initializing baselines...")

        baselines = {}

        # Baseline A: Gaussian Filter
        baselines["gaussian"] = GaussianFilterBaseline(sigma=1.0)
        print("   ✓ Gaussian Filter (σ=1.0)")

        # Baseline B: Vanilla U-Net
        unet = VanillaUNet(in_channels=1, out_channels=1).to(self.device)
        unet.eval()
        total_params = sum(p.numel() for p in unet.parameters())
        baselines["unet"] = unet
        print(f"   ✓ Vanilla U-Net ({total_params:,} parameters)")

        # Optional: Swin-UNet (if checkpoint provided)
        if self.swin_checkpoint and self.swin_checkpoint.exists():
            swin = self._load_swin_unet()
            baselines["swin_unet"] = swin
            print(f"   ✓ Swin-UNet (from checkpoint)")

        print()
        return baselines

    def _load_swin_unet(self) -> nn.Module:
        """Load trained Swin-UNet."""
        model = SwinUNet(
            img_size=256,
            patch_size=4,
            in_channels=1,
            num_classes=1,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            decoder_depths=[2, 2, 2],
            num_heads=[3, 6, 12, 24],
            window_size=8,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=nn.LayerNorm,
        )

        checkpoint = torch.load(self.swin_checkpoint, map_location=self.device)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "") if k.startswith("module.") else k
            new_state_dict[name] = v

        model.load_state_dict(new_state_dict, strict=False)
        model = model.to(self.device)
        model.eval()

        return model

    def calculate_metrics(
        self, pred: np.ndarray, target: np.ndarray
    ) -> Dict[str, float]:
        """Calculate PSNR and SSIM"""
        pred = np.clip(pred, 0, 1)
        target = np.clip(target, 0, 1)

        psnr_val = psnr(target, pred, data_range=1.0)
        ssim_val = ssim(target, pred, data_range=1.0)

        return {"psnr": float(psnr_val), "ssim": float(ssim_val)}

    def evaluate_gaussian(self) -> pd.DataFrame:
        """Evaluate Gaussian filter baseline"""
        print("🔍 Evaluating Gaussian Filter...")

        results = []
        gaussian = self.baselines["gaussian"]

        for batch in tqdm(self.test_loader, desc="Gaussian"):
            inputs = batch["input"].numpy()  # (1, 1, H, W)
            targets = batch["target"].numpy()  # (1, 1, H, W)
            subject_id = batch["subject_id"][0]
            slice_idx = batch["slice_idx"].item()

            # Denoise
            noisy = inputs[0, 0]  # (H, W)
            denoised = gaussian.denoise(noisy)
            target = targets[0, 0]  # (H, W)

            # Calculate metrics
            metrics = self.calculate_metrics(denoised, target)

            results.append(
                {
                    "method": "Gaussian",
                    "subject_id": subject_id,
                    "slice_idx": slice_idx,
                    **metrics,
                }
            )

        return pd.DataFrame(results)

    def evaluate_unet(self) -> pd.DataFrame:
        """Evaluate Vanilla U-Net baseline"""
        print("🔍 Evaluating Vanilla U-Net...")

        results = []
        unet = self.baselines["unet"]

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="U-Net"):
                inputs = batch["input"].to(self.device)  # (1, 1, H, W)
                targets = batch["target"].to(self.device)  # (1, 1, H, W)
                subject_id = batch["subject_id"][0]
                slice_idx = batch["slice_idx"].item()

                # Forward pass
                outputs = unet(inputs)

                # Convert to numpy
                pred_np = outputs.squeeze().cpu().numpy()
                target_np = targets.squeeze().cpu().numpy()

                # Calculate metrics
                metrics = self.calculate_metrics(pred_np, target_np)

                results.append(
                    {
                        "method": "Vanilla_UNet",
                        "subject_id": subject_id,
                        "slice_idx": slice_idx,
                        **metrics,
                    }
                )

        return pd.DataFrame(results)

    def evaluate_swin_unet(self) -> pd.DataFrame:
        """Evaluate Swin-UNet (if available)"""
        if "swin_unet" not in self.baselines:
            print("⚠️  Swin-UNet checkpoint not provided, skipping...")
            return pd.DataFrame()

        print("🔍 Evaluating Swin-UNet...")

        results = []
        swin = self.baselines["swin_unet"]

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Swin-UNet"):
                inputs = batch["input"].to(self.device)
                targets = batch["target"].to(self.device)
                subject_id = batch["subject_id"][0]
                slice_idx = batch["slice_idx"].item()

                outputs = swin(inputs)

                pred_np = outputs.squeeze().cpu().numpy()
                target_np = targets.squeeze().cpu().numpy()

                metrics = self.calculate_metrics(pred_np, target_np)

                results.append(
                    {
                        "method": "Swin_UNet",
                        "subject_id": subject_id,
                        "slice_idx": slice_idx,
                        **metrics,
                    }
                )

        return pd.DataFrame(results)

    def visualize_comparisons(self, num_samples: int = 5):
        """Create visual comparison of all methods"""
        print(f"🎨 Creating visual comparisons ({num_samples} samples)...\n")

        # Randomly select samples
        total_samples = len(self.test_loader.dataset)
        random_indices = np.random.choice(total_samples, num_samples, replace=False)

        # Collect predictions from all methods
        samples = []

        for idx in tqdm(random_indices, desc="Collecting samples"):
            batch = self.test_loader.dataset[idx]

            noisy = batch["input"].numpy()[0]  # (H, W)
            target = batch["target"].numpy()[0]  # (H, W)

            # Gaussian
            gaussian_out = self.baselines["gaussian"].denoise(noisy)

            # U-Net
            with torch.no_grad():
                unet_input = batch["input"].unsqueeze(0).to(self.device)
                unet_out = self.baselines["unet"](unet_input).squeeze().cpu().numpy()

            # Swin-UNet (if available)
            if "swin_unet" in self.baselines:
                with torch.no_grad():
                    swin_input = batch["input"].unsqueeze(0).to(self.device)
                    swin_out = (
                        self.baselines["swin_unet"](swin_input).squeeze().cpu().numpy()
                    )
            else:
                swin_out = None

            samples.append(
                {
                    "noisy": noisy,
                    "gaussian": gaussian_out,
                    "unet": unet_out,
                    "swin": swin_out,
                    "target": target,
                    "subject_id": batch["subject_id"],
                    "slice_idx": batch["slice_idx"],
                }
            )

        # Create figure
        n_cols = 5 if swin_out is not None else 4
        fig = plt.figure(figsize=(4 * n_cols, 4 * num_samples))
        gs = GridSpec(num_samples, n_cols, figure=fig, hspace=0.3, wspace=0.2)

        for i, sample in enumerate(samples):
            col = 0

            # Noisy
            ax = fig.add_subplot(gs[i, col])
            ax.imshow(sample["noisy"], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"Noisy\n{sample['subject_id']}, Slice {sample['slice_idx']}")
            ax.axis("off")
            col += 1

            # Gaussian
            ax = fig.add_subplot(gs[i, col])
            ax.imshow(sample["gaussian"], cmap="gray", vmin=0, vmax=1)
            psnr_g = psnr(sample["target"], sample["gaussian"], data_range=1.0)
            ax.set_title(f"Gaussian\nPSNR: {psnr_g:.2f} dB")
            ax.axis("off")
            col += 1

            # U-Net
            ax = fig.add_subplot(gs[i, col])
            ax.imshow(sample["unet"], cmap="gray", vmin=0, vmax=1)
            psnr_u = psnr(sample["target"], sample["unet"], data_range=1.0)
            ax.set_title(f"Vanilla U-Net\nPSNR: {psnr_u:.2f} dB")
            ax.axis("off")
            col += 1

            # Swin-UNet (if available)
            if sample["swin"] is not None:
                ax = fig.add_subplot(gs[i, col])
                ax.imshow(sample["swin"], cmap="gray", vmin=0, vmax=1)
                psnr_s = psnr(sample["target"], sample["swin"], data_range=1.0)
                ax.set_title(f"Swin-UNet\nPSNR: {psnr_s:.2f} dB")
                ax.axis("off")
                col += 1

            # Ground Truth
            ax = fig.add_subplot(gs[i, col])
            ax.imshow(sample["target"], cmap="gray", vmin=0, vmax=1)
            ax.set_title("Ground Truth")
            ax.axis("off")

        plt.suptitle(
            "Baseline Comparison - Test Set Samples",
            fontsize=16,
            fontweight="bold",
            y=0.995,
        )

        # Save
        vis_path = self.output_dir / "visualizations" / "baseline_comparison.png"
        plt.savefig(vis_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"   ✓ Saved: {vis_path}\n")

    def generate_report(self, all_results: pd.DataFrame):
        """Generate comparison report"""
        print("📝 Generating comparison report...\n")

        report_lines = []
        report_lines.append("# Baseline Comparison Report")
        report_lines.append("## PET Image Denoising - Phase 2")
        report_lines.append("")
        report_lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(
            f"**Test Samples:** {len(all_results) // len(all_results['method'].unique())}"
        )
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

        # Summary statistics
        report_lines.append("## Summary Statistics")
        report_lines.append("")
        report_lines.append("| Method | PSNR (dB) | SSIM | ")
        report_lines.append("|--------|-----------|------|")

        for method in all_results["method"].unique():
            method_data = all_results[all_results["method"] == method]
            psnr_mean = method_data["psnr"].mean()
            psnr_std = method_data["psnr"].std()
            ssim_mean = method_data["ssim"].mean()
            ssim_std = method_data["ssim"].std()

            report_lines.append(
                f"| {method} | {psnr_mean:.2f} ± {psnr_std:.2f} | "
                f"{ssim_mean:.4f} ± {ssim_std:.4f} |"
            )

        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

        # Detailed comparison
        report_lines.append("## Detailed Metrics")
        report_lines.append("")

        for method in all_results["method"].unique():
            method_data = all_results[all_results["method"] == method]

            report_lines.append(f"### {method}")
            report_lines.append("")
            report_lines.append(
                f"- **PSNR:** {method_data['psnr'].mean():.4f} ± {method_data['psnr'].std():.4f} dB"
            )
            report_lines.append(f"  - Min: {method_data['psnr'].min():.2f} dB")
            report_lines.append(f"  - Max: {method_data['psnr'].max():.2f} dB")
            report_lines.append(
                f"- **SSIM:** {method_data['ssim'].mean():.4f} ± {method_data['ssim'].std():.4f}"
            )
            report_lines.append(f"  - Min: {method_data['ssim'].min():.4f}")
            report_lines.append(f"  - Max: {method_data['ssim'].max():.4f}")
            report_lines.append("")

        # Save report
        report_path = self.output_dir / "baseline_comparison_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))

        print(f"   ✓ Saved: {report_path}\n")

    def run(self):
        """Execute complete baseline comparison"""
        start_time = datetime.now()

        # Evaluate all baselines
        gaussian_results = self.evaluate_gaussian()
        unet_results = self.evaluate_unet()
        swin_results = self.evaluate_swin_unet()

        # Combine results
        all_results = pd.concat(
            [gaussian_results, unet_results, swin_results], ignore_index=True
        )

        # Save CSV
        csv_path = self.output_dir / "baseline_results.csv"
        all_results.to_csv(csv_path, index=False)
        print(f"💾 Saved results: {csv_path}\n")

        # Print summary
        print(f"{'=' * 70}")
        print("📊 BASELINE COMPARISON SUMMARY")
        print(f"{'=' * 70}\n")

        for method in all_results["method"].unique():
            method_data = all_results[all_results["method"] == method]
            print(
                f"{method:20s} | "
                f"PSNR: {method_data['psnr'].mean():.2f} ± {method_data['psnr'].std():.2f} dB | "
                f"SSIM: {method_data['ssim'].mean():.4f} ± {method_data['ssim'].std():.4f}"
            )

        print(f"\n{'=' * 70}\n")

        # Visualizations
        self.visualize_comparisons(num_samples=5)

        # Generate report
        self.generate_report(all_results)

        # Final summary
        elapsed_time = (datetime.now() - start_time).total_seconds()

        print(f"{'=' * 70}")
        print("✅ BASELINE COMPARISON COMPLETE!")
        print(f"{'=' * 70}")
        print(f"⏱️  Total time: {elapsed_time:.1f}s ({elapsed_time / 60:.1f} min)")
        print(f"📁 All results saved to: {self.output_dir}")
        print(f"{'=' * 70}\n")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Baseline Comparison for PET Denoising"
    )

    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to slice_metadata.json",
    )

    parser.add_argument(
        "--swin_checkpoint",
        type=str,
        default=None,
        help="Path to trained Swin-UNet checkpoint (optional)",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments/baselines",
        help="Directory to save results",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference",
    )

    args = parser.parse_args()

    evaluator = BaselineEvaluator(
        metadata_path=args.metadata,
        swin_checkpoint=args.swin_checkpoint,
        output_dir=args.output_dir,
        device=args.device,
    )

    evaluator.run()


if __name__ == "__main__":
    main()
