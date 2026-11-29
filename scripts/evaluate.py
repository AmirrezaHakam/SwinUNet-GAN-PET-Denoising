"""Test-set quantitative and qualitative evaluation script for SwinPix."""

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PETDataset
from src.models.swin_unet import SwinUNet


class SmartCheckpointLoader:
    """Load Phase 2 or Phase 3 checkpoints with flexible state-dict handling."""

    @staticmethod
    def strip_module_prefix(state_dict: Dict) -> Dict:
        """Remove ``module.`` prefix from DataParallel checkpoints."""
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith("module.") else k
            new_state_dict[name] = v
        return new_state_dict

    @staticmethod
    def load_checkpoint(checkpoint_path: str, device: torch.device) -> Dict:
        """Extract generator/model weights from a checkpoint file."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        if "generator_state_dict" in checkpoint:
            state_dict = checkpoint["generator_state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        state_dict = SmartCheckpointLoader.strip_module_prefix(state_dict)
        return OrderedDict(
            (k, v) for k, v in state_dict.items() if not k.startswith("perceptual_loss")
        )

    @staticmethod
    def load_model_with_checkpoint(
        model: nn.Module, checkpoint_path: str, device: torch.device
    ) -> nn.Module:
        """Load state dict into model with strict-then-loose fallback."""
        state_dict = SmartCheckpointLoader.load_checkpoint(checkpoint_path, device)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            model.load_state_dict(state_dict, strict=False)
        return model


class ModelEvaluator:
    """Complete evaluation pipeline for Phase 2 and Phase 3 PET denoising."""

    def __init__(
        self,
        checkpoint_path: str,
        test_csv: str,
        output_dir: str,
        config_path: str = None,
        device: str = "cuda",
    ):
        self.checkpoint_path = checkpoint_path
        self.test_csv = test_csv
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_cfg = self._load_model_cfg(config_path)
        self.device = torch.device(
            device if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model = self._setup_model()
        self.test_loader = self._setup_data()

    @staticmethod
    def _load_model_cfg(config_path: str = None) -> dict:
        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            return cfg["model"].get("generator", cfg["model"])
        return {
            "img_size": 256,
            "patch_size": 4,
            "in_channels": 1,
            "num_classes": 1,
            "embed_dim": 96,
            "depths": [2, 2, 6, 2],
            "decoder_depths": [2, 2, 2],
            "num_heads": [3, 6, 12, 24],
            "window_size": 8,
            "mlp_ratio": 4.0,
            "dropout": 0.0,
            "attn_dropout": 0.0,
        }

    def _setup_model(self) -> nn.Module:
        model = SwinUNet(
            img_size=self.model_cfg.get("img_size", 256),
            patch_size=self.model_cfg.get("patch_size", 4),
            in_channels=self.model_cfg.get("in_channels", 1),
            num_classes=self.model_cfg.get("num_classes", 1),
            embed_dim=self.model_cfg.get("embed_dim", 96),
            depths=self.model_cfg.get("depths", [2, 2, 6, 2]),
            decoder_depths=self.model_cfg.get("decoder_depths", [2, 2, 2]),
            num_heads=self.model_cfg.get("num_heads", [3, 6, 12, 24]),
            window_size=self.model_cfg.get("window_size", 8),
            mlp_ratio=self.model_cfg.get("mlp_ratio", 4.0),
            dropout=self.model_cfg.get("dropout", 0.0),
            attn_dropout=self.model_cfg.get("attn_dropout", 0.0),
        )
        model = SmartCheckpointLoader.load_model_with_checkpoint(
            model, self.checkpoint_path, self.device
        )
        return model.to(self.device).eval()

    def _setup_data(self) -> DataLoader:
        test_dataset = PETDataset(
            csv_path=self.test_csv,
            mode="test",
            image_size=self.model_cfg.get("img_size", 256),
            normalize_method="minmax",
            percentile_range=(1.0, 99.0),
        )
        return DataLoader(
            test_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True
        )

    @staticmethod
    def calculate_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """Compute PSNR, SSIM, RMSE, and MAE for a single slice pair in [0, 1]."""
        pred = np.clip(pred, 0, 1)
        target = np.clip(target, 0, 1)
        return {
            "psnr": float(psnr(target, pred, data_range=1.0)),
            "ssim": float(ssim(target, pred, data_range=1.0)),
            "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
            "mae": float(np.mean(np.abs(pred - target))),
        }

    def visualize_comparison(
        self,
        noisy: np.ndarray,
        pred: np.ndarray,
        target: np.ndarray,
        metrics: Dict[str, float],
        save_path: Path,
        title: str = "",
    ) -> None:
        """Render a 4-panel comparison: Noisy | Prediction | GT | Absolute Error."""
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(noisy, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Noisy Input", fontsize=14, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(
            f'Prediction\nPSNR: {metrics["psnr"]:.2f} dB\nSSIM: {metrics["ssim"]:.4f}',
            fontsize=14,
            fontweight="bold",
        )
        axes[1].axis("off")

        axes[2].imshow(target, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("Ground Truth", fontsize=14, fontweight="bold")
        axes[2].axis("off")

        diff = np.abs(pred - target)
        im = axes[3].imshow(diff, cmap="hot", vmin=0, vmax=0.5)
        axes[3].set_title(
            f'Absolute Difference\nRMSE: {metrics["rmse"]:.4f}',
            fontsize=14,
            fontweight="bold",
        )
        axes[3].axis("off")
        plt.colorbar(im, ax=axes[3], fraction=0.046)

        if title:
            fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def evaluate(self) -> None:
        """Run full test-set evaluation and save CSV metrics + visualizations."""
        results = []
        all_metrics: Dict[str, List[float]] = {
            "psnr": [],
            "ssim": [],
            "rmse": [],
            "mae": [],
        }

        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.test_loader, desc="Evaluating")):
                noisy = batch["input"].to(self.device)  # (1, 1, H, W)
                target = batch["target"].to(self.device)  # (1, 1, H, W)
                pred = self.model(noisy)  # (1, 1, H, W)

                noisy_np = noisy.squeeze().cpu().numpy()
                pred_np = pred.squeeze().cpu().numpy()
                target_np = target.squeeze().cpu().numpy()

                metrics = self.calculate_metrics(pred_np, target_np)
                results.append(
                    {
                        "sample_id": idx,
                        **metrics,
                        "noisy": noisy_np,
                        "pred": pred_np,
                        "target": target_np,
                    }
                )
                for key in all_metrics:
                    all_metrics[key].append(metrics[key])

        self._save_csv_report(results)
        self._print_summary(all_metrics)
        self._generate_visualizations(results, all_metrics["psnr"])

    def _save_csv_report(self, results: List[Dict]) -> None:
        csv_path = self.output_dir / "test_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["sample_id", "psnr", "ssim", "rmse", "mae"]
            )
            writer.writeheader()
            for result in results:
                writer.writerow(
                    {
                        "sample_id": result["sample_id"],
                        "psnr": f"{result['psnr']:.4f}",
                        "ssim": f"{result['ssim']:.4f}",
                        "rmse": f"{result['rmse']:.6f}",
                        "mae": f"{result['mae']:.6f}",
                    }
                )

    def _print_summary(self, all_metrics: Dict[str, List[float]]) -> None:
        print(f"{'Metric':<10} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
        print("-" * 58)
        for metric, values in all_metrics.items():
            vals = np.array(values)
            print(
                f"{metric.upper():<10} {vals.mean():<12.4f} {vals.std():<12.4f} "
                f"{vals.min():<12.4f} {vals.max():<12.4f}"
            )

    def _generate_visualizations(
        self, results: List[Dict], psnr_values: List[float]
    ) -> None:
        sorted_indices = np.argsort(psnr_values)
        for rank, idx in enumerate(sorted_indices[-3:][::-1], 1):
            r = results[idx]
            self.visualize_comparison(
                r["noisy"],
                r["pred"],
                r["target"],
                {k: r[k] for k in ("psnr", "ssim", "rmse", "mae")},
                self.output_dir / f"best_{rank}_sample_{r['sample_id']}.png",
                title=f"Best Case #{rank} (PSNR: {r['psnr']:.2f} dB)",
            )
        for rank, idx in enumerate(sorted_indices[:3], 1):
            r = results[idx]
            self.visualize_comparison(
                r["noisy"],
                r["pred"],
                r["target"],
                {k: r[k] for k in ("psnr", "ssim", "rmse", "mae")},
                self.output_dir / f"worst_{rank}_sample_{r['sample_id']}.png",
                title=f"Worst Case #{rank} (PSNR: {r['psnr']:.2f} dB)",
            )


def main() -> None:
    """Parse CLI arguments and run test-set evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate SwinPix PET Denoising Model")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint (.pth)"
    )
    parser.add_argument(
        "--test_csv", type=str, required=True, help="Path to test split CSV"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs/phase3_gan.yaml"),
        help="Optional YAML config specifying model architecture",
    )
    parser.add_argument(
        "--device", type=str, default="cuda", choices=["cuda", "cpu"]
    )
    args = parser.parse_args()

    evaluator = ModelEvaluator(
        checkpoint_path=args.checkpoint,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        config_path=args.config,
        device=args.device,
    )
    evaluator.evaluate()


if __name__ == "__main__":
    main()
