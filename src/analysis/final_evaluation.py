"""Evaluation runner for trained Swin-UNet checkpoints."""

import argparse
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.dataset import PETDataset
from src.models.swin_unet import SwinUNet


class FinalEvaluator:
    def __init__(
        self,
        config_path: Path,
        checkpoint_path: Path,
        test_csv_path: Path,
        output_dir: Path,
        device: str = "cuda",
    ):
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.test_csv_path = test_csv_path
        self.output_dir = output_dir

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)

        # Load Config
        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device(
            device if device == "cuda" and torch.cuda.is_available() else "cpu"
        )

        print(f"✅ Configuration Loaded")
        print(f"   Checkpoint: {self.checkpoint_path.name}")
        print(f"   Test Data: {self.test_csv_path.name}")

        self.model = self._load_model()
        self.test_loader = self._setup_data()

    def _load_model(self) -> nn.Module:
        print("🏗️ Loading model...")
        model_cfg = self.config["model"]

        # Initialize model
        model = SwinUNet(
            img_size=model_cfg.get("img_size", 256),
            patch_size=model_cfg.get("patch_size", 4),
            in_chans=model_cfg.get("in_channels", 1),
            num_classes=1,
            embed_dim=model_cfg.get("embed_dim", 96),
            depths=model_cfg.get("depths", [2, 2, 6, 2]),
            depths_decoder=model_cfg.get("decoder_depths", [2, 2, 2]),
            num_heads=model_cfg.get("num_heads", [3, 6, 12, 24]),
            window_size=model_cfg.get("window_size", 7),
            mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=nn.LayerNorm,
            ape=False,
            patch_norm=True,
            use_checkpoint=False,
            final_upsample="expand_first",
        )

        # Load weights
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        # Clean state dict
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        try:
            model.load_state_dict(new_state_dict, strict=True)
            print("   ✓ Weights loaded (strict)")
        except:
            print("   ⚠️ Strict loading failed, trying flexible...")
            model.load_state_dict(new_state_dict, strict=False)

        model = model.to(self.device)
        model.eval()
        return model

    def _setup_data(self) -> DataLoader:
        print("📊 Setting up test data...")

        # CORRECTED: Removed 'augment' argument.
        # In test mode, we don't need augmentation anyway.
        # This fixes the TypeError if the Dataset class definition varies.
        test_dataset = PETDataset(
            csv_path=str(self.test_csv_path),
            mode="test",
            image_size=self.config["model"].get("img_size", 256),
            normalize_method="minmax",
        )

        return DataLoader(
            test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
        )

    def calculate_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict:
        pred = np.clip(pred, 0, 1)
        target = np.clip(target, 0, 1)

        return {
            "psnr": float(psnr(target, pred, data_range=1.0)),
            "ssim": float(ssim(target, pred, data_range=1.0)),
            "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
            "mae": float(np.mean(np.abs(pred - target))),
        }

    def evaluate(self):
        print("🔬 Running evaluation...")
        results = []

        with torch.no_grad():
            for batch in tqdm(self.test_loader):
                inputs = batch["input"].to(self.device)
                targets = batch["target"].to(self.device)
                subject_id = batch["subject_id"][0]

                outputs = self.model(inputs)

                pred_np = outputs.squeeze().cpu().numpy()
                target_np = targets.squeeze().cpu().numpy()

                metrics = self.calculate_metrics(pred_np, target_np)
                results.append({"subject_id": subject_id, **metrics})

        df = pd.DataFrame(results)

        # Save results
        csv_path = self.output_dir / "test_results.csv"
        df.to_csv(csv_path, index=False)

        print("\n📊 FINAL RESULTS (Average):")
        print(f"   PSNR: {df['psnr'].mean():.2f} ± {df['psnr'].std():.2f}")
        print(f"   SSIM: {df['ssim'].mean():.4f} ± {df['ssim'].std():.4f}")
        print(f"   Saved to: {csv_path}")

        self.visualize_best_worst(df)

    def visualize_best_worst(self, df, num=3):
        print("🎨 Generating Best/Worst visualizations...")

        # Sort by PSNR
        sorted_df = df.sort_values(by="psnr", ascending=False)
        best_subjects = sorted_df.head(num)["subject_id"].tolist()
        worst_subjects = sorted_df.tail(num)["subject_id"].tolist()

        target_ids = best_subjects + worst_subjects

        fig, axes = plt.subplots(len(target_ids), 3, figsize=(12, 4 * len(target_ids)))

        # Find these samples in dataset
        count = 0
        # Create a mapping for faster access
        # Note: This is inefficient for huge datasets but fine for test sets
        for i in range(len(self.test_loader.dataset)):
            sample = self.test_loader.dataset[i]
            sid = sample["subject_id"]

            if sid in target_ids:
                # Process
                inp = sample["input"].unsqueeze(0).to(self.device)
                tgt = sample["target"].unsqueeze(0).to(self.device)
                with torch.no_grad():
                    out = self.model(inp)

                # Determine row index
                row = target_ids.index(sid)

                # Handle single sample case
                ax_row = axes[row] if len(target_ids) > 1 else axes

                # 1. Input (Noisy)
                ax_row[0].imshow(inp.squeeze().cpu().numpy(), cmap="gray")
                ax_row[0].set_title(f"{sid}\nInput (Low Dose)")
                ax_row[0].axis("off")

                # 2. Output (Denoised)
                psnr_val = df[df["subject_id"] == sid]["psnr"].values[0]
                ssim_val = df[df["subject_id"] == sid]["ssim"].values[0]
                ax_row[1].imshow(out.squeeze().cpu().numpy(), cmap="gray")
                ax_row[1].set_title(
                    f"Denoised\nPSNR: {psnr_val:.2f} | SSIM: {ssim_val:.3f}"
                )
                ax_row[1].axis("off")

                # 3. Target (Ground Truth)
                ax_row[2].imshow(tgt.squeeze().cpu().numpy(), cmap="gray")
                ax_row[2].set_title("Target (Full Dose)")
                ax_row[2].axis("off")

                count += 1
                if count >= len(target_ids):
                    break

        plt.tight_layout()
        save_path = self.output_dir / "visualizations" / "best_worst_cases.png"
        plt.savefig(save_path)
        print(f"   ✓ Visualization saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()

    evaluator = FinalEvaluator(
        config_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        test_csv_path=Path(args.test_csv),
        output_dir=Path(args.output_dir),
    )
    evaluator.evaluate()
