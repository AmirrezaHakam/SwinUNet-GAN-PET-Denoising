"""Training engine for Phase 2 PET denoising using Hybrid Swin-UNet."""

import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.dataset import PETDataset
from src.losses.charbonnier_loss import CharbonnierLoss
from src.losses.losses import HybridLoss
from src.models.swin_unet import SwinUNet


class PETTrainer:
    """
    Complete training pipeline for PET denoising

    Handles model initialization, data loading, training loop,
    validation, metrics calculation, and checkpoint management
    """

    def __init__(self, config_path: str):
        """
        Initialize trainer with configuration

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()

        self.device = self._setup_device()
        self._set_seeds()

        self.exp_name = self.config["experiment"]["name"]
        output_base = self.config["experiment"].get("output_dir", "experiments")
        self.output_dir = Path(output_base) / self.exp_name
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"

        self._create_directories()
        self._setup_logging()

        print(f"🚀 Initializing Experiment: {self.exp_name}")
        print(f"📁 Output Directory: {self.output_dir}")
        print(f"🔧 Device: {self.device}")

    def _load_config(self) -> dict:
        """Load YAML configuration file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            config = yaml.safe_load(f)

        return config

    def _setup_device(self) -> torch.device:
        """Setup computing device (CUDA/CPU)"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"🎮 CUDA Available: {torch.cuda.get_device_name()}")
            print(
                f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            device = torch.device("cpu")
            print("💻 Using CPU (CUDA not available)")

        return device

    def _set_seeds(self):
        """Set random seeds for reproducibility"""
        seed = self.config["experiment"].get("seed", 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"🎲 Random seed set: {seed}")

    def _create_directories(self):
        """Create necessary directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)

    def _setup_logging(self):
        """Initialize CSV logging"""
        self.log_file = self.logs_dir / "training_log.csv"

        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_l1",
                    "train_ssim",
                    "train_freq",
                    "val_loss",
                    "val_psnr",
                    "val_ssim",
                    "learning_rate",
                    "time_elapsed",
                ]
            )

    def _setup_data(self) -> Tuple[DataLoader, DataLoader]:
        """Setup train and validation data loaders"""
        print("\n📊 Setting up data loaders...")

        data_config = self.config["data"]
        augment_config = data_config.get("augmentation", {})

        train_dataset = PETDataset(
            csv_path=data_config["train_csv"],
            mode="train",
            normalize_method="minmax",
            percentile_range=(1.0, 99.0),
            augment_config=augment_config,
        )

        val_dataset = PETDataset(
            csv_path=data_config["val_csv"],
            mode="val",
            normalize_method="minmax",
            percentile_range=(1.0, 99.0),
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=data_config["batch_size"],
            shuffle=True,
            num_workers=data_config.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=data_config["batch_size"],
            shuffle=False,
            num_workers=data_config.get("num_workers", 4),
            pin_memory=True,
            drop_last=False,
        )

        print(f"   ✓ Train samples: {len(train_dataset)}")
        print(f"   ✓ Val samples: {len(val_dataset)}")
        print(f"   ✓ Batch size: {data_config['batch_size']}")

        return train_loader, val_loader

    def _setup_model(self) -> nn.Module:
        """Initialize Swin-UNet model"""
        print("\n🏗️ Setting up model...")

        model_config = self.config["model"]

        model = SwinUNet(
            img_size=model_config["img_size"],
            patch_size=model_config["patch_size"],
            in_channels=model_config["in_channels"],
            num_classes=model_config["num_classes"],
            embed_dim=model_config["embed_dim"],
            depths=model_config["depths"],
            decoder_depths=model_config["decoder_depths"],
            num_heads=model_config["num_heads"],
            window_size=model_config["window_size"],
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
            attn_dropout=model_config["attn_dropout"],
        )

        model = model.to(self.device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"   ✓ Model: Hybrid Swin-UNet")
        print(f"   ✓ Total parameters: {total_params:,}")
        print(f"   ✓ Trainable parameters: {trainable_params:,}")
        print(f"   ✓ Model size: {total_params * 4 / 1e6:.1f} MB")

        return model

    def _setup_optimizer_scheduler(
        self, model: nn.Module
    ) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
        """Setup optimizer and learning rate scheduler"""
        print("\n⚙️ Setting up optimizer and scheduler...")

        optim_config = self.config["training"]["optimizer"]
        sched_config = self.config["training"]["scheduler"]

        optimizer = AdamW(
            model.parameters(),
            lr=optim_config["lr"],
            weight_decay=optim_config["weight_decay"],
            betas=optim_config.get("betas", (0.9, 0.999)),
        )

        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=sched_config["T_0"],
            T_mult=sched_config.get("T_mult", 1),
            eta_min=sched_config.get("eta_min", 1e-6),
        )

        print(
            f"   ✓ Optimizer: AdamW (lr={optim_config['lr']}, wd={optim_config['weight_decay']})"
        )
        print(
            f"   ✓ Scheduler: CosineAnnealingWarmRestarts (T_0={sched_config['T_0']})"
        )

        return optimizer, scheduler

    def _setup_criterion(self) -> nn.Module:
        """Setup loss function with Charbonnier Loss"""
        print("\n📉 Setting up loss function...")

        loss_config = self.config["training"]["loss"]

        charbonnier_epsilon = loss_config.get("charbonnier_epsilon", 1e-3)
        charbonnier_loss = CharbonnierLoss(epsilon=charbonnier_epsilon)

        criterion = HybridLoss(
            base_loss=charbonnier_loss,
            l1_weight=loss_config["l1_weight"],
            ssim_weight=loss_config["ssim_weight"],
            freq_weight=loss_config.get("freq_weight", 0.1),
        )

        print(f"   ✓ Loss: HybridLoss with CharbonnierLoss (ε={charbonnier_epsilon})")
        print(
            f"   ✓ Weights: L1={loss_config['l1_weight']}, "
            f"SSIM={loss_config['ssim_weight']}, "
            f"Freq={loss_config.get('freq_weight', 0.1)}"
        )

        return criterion

    def calculate_psnr(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """
        Calculate Peak Signal-to-Noise Ratio

        Args:
            pred: Predicted images (B, 1, H, W)
            target: Target images (B, 1, H, W)

        Returns:
            PSNR value in dB
        """
        mse = torch.mean((pred - target) ** 2)
        if mse == 0:
            return float("inf")

        max_val = 1.0
        psnr = 20 * torch.log10(max_val / torch.sqrt(mse))

        return psnr.item()

    def calculate_ssim(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """
        Calculate Structural Similarity Index

        Args:
            pred: Predicted images (B, 1, H, W)
            target: Target images (B, 1, H, W)

        Returns:
            SSIM value [0, 1]
        """

        def ssim_single(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
            C1 = 0.01**2
            C2 = 0.03**2

            mu1 = torch.mean(img1)
            mu2 = torch.mean(img2)

            mu1_sq = mu1**2
            mu2_sq = mu2**2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = torch.mean(img1**2) - mu1_sq
            sigma2_sq = torch.mean(img2**2) - mu2_sq
            sigma12 = torch.mean(img1 * img2) - mu1_mu2

            numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
            denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

            return numerator / denominator

        ssim_vals = []
        for i in range(pred.size(0)):
            ssim_val = ssim_single(pred[i], target[i])
            ssim_vals.append(ssim_val)

        return torch.stack(ssim_vals).mean().item()

    def train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Train for one epoch

        Args:
            model: Swin-UNet model
            train_loader: Training data loader
            criterion: Loss function
            optimizer: Optimizer
            epoch: Current epoch number

        Returns:
            Dictionary with training metrics
        """
        model.train()

        total_loss = 0.0
        total_l1 = 0.0
        total_ssim = 0.0
        total_freq = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)

        for batch in pbar:
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss_dict = criterion(outputs, targets)
            total_loss_batch = loss_dict["total_loss"]

            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += total_loss_batch.item()
            total_l1 += loss_dict["l1_loss"].item()
            total_ssim += loss_dict["ssim_loss"].item()
            total_freq += loss_dict["freq_loss"].item()
            num_batches += 1

            pbar.set_postfix(
                {
                    "Loss": f"{total_loss_batch.item():.4f}",
                    "L1": f"{loss_dict['l1_loss'].item():.4f}",
                    "SSIM": f"{loss_dict['ssim_loss'].item():.4f}",
                }
            )

        metrics = {
            "train_loss": total_loss / num_batches,
            "train_l1": total_l1 / num_batches,
            "train_ssim": total_ssim / num_batches,
            "train_freq": total_freq / num_batches,
        }

        return metrics

    def validate_epoch(
        self, model: nn.Module, val_loader: DataLoader, criterion: nn.Module, epoch: int
    ) -> Dict[str, float]:
        """
        Validate for one epoch

        Args:
            model: Swin-UNet model
            val_loader: Validation data loader
            criterion: Loss function
            epoch: Current epoch number

        Returns:
            Dictionary with validation metrics
        """
        model.eval()

        total_loss = 0.0
        total_psnr = 0.0
        total_ssim = 0.0
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)

            for batch in pbar:
                inputs = batch["input"].to(self.device)
                targets = batch["target"].to(self.device)

                outputs = model(inputs)

                loss_dict = criterion(outputs, targets)
                total_loss += loss_dict["total_loss"].item()

                psnr = self.calculate_psnr(outputs, targets)
                ssim = self.calculate_ssim(outputs, targets)

                total_psnr += psnr
                total_ssim += ssim
                num_batches += 1

                pbar.set_postfix(
                    {
                        "Loss": f"{loss_dict['total_loss'].item():.4f}",
                        "PSNR": f"{psnr:.2f}",
                        "SSIM": f"{ssim:.4f}",
                    }
                )

        metrics = {
            "val_loss": total_loss / num_batches,
            "val_psnr": total_psnr / num_batches,
            "val_ssim": total_ssim / num_batches,
        }

        return metrics

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        latest_path = self.checkpoints_dir / "latest.pth"
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = self.checkpoints_dir / "best.pth"
            torch.save(checkpoint, best_path)
            print(f"   🏆 Best model saved (val_loss={metrics['val_loss']:.4f})")

    def log_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
        elapsed_time: float,
    ):
        """Log metrics to CSV file"""
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch + 1,
                    train_metrics["train_loss"],
                    train_metrics["train_l1"],
                    train_metrics["train_ssim"],
                    train_metrics["train_freq"],
                    val_metrics["val_loss"],
                    val_metrics["val_psnr"],
                    val_metrics["val_ssim"],
                    lr,
                    elapsed_time,
                ]
            )

    def train(self):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"STARTING TRAINING: {self.exp_name}")
        print(f"{'='*70}")

        start_time = datetime.now()

        train_loader, val_loader = self._setup_data()
        model = self._setup_model()
        optimizer, scheduler = self._setup_optimizer_scheduler(model)
        criterion = self._setup_criterion()

        num_epochs = self.config["training"]["epochs"]
        best_val_loss = float("inf")

        print(f"\n🚀 Starting training for {num_epochs} epochs...")
        print(f"{'='*70}")

        for epoch in range(num_epochs):
            epoch_start = datetime.now()

            train_metrics = self.train_epoch(
                model, train_loader, criterion, optimizer, epoch
            )

            val_metrics = self.validate_epoch(model, val_loader, criterion, epoch)

            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]

            epoch_time = (datetime.now() - epoch_start).total_seconds()

            is_best = val_metrics["val_loss"] < best_val_loss
            if is_best:
                best_val_loss = val_metrics["val_loss"]

            all_metrics = {**train_metrics, **val_metrics}
            self.save_checkpoint(
                model, optimizer, scheduler, epoch, all_metrics, is_best
            )

            self.log_metrics(epoch, train_metrics, val_metrics, current_lr, epoch_time)

            print(
                f"Epoch {epoch+1:3d}/{num_epochs} | "
                f"Train: {train_metrics['train_loss']:.4f} | "
                f"Val: {val_metrics['val_loss']:.4f} | "
                f"PSNR: {val_metrics['val_psnr']:.2f} | "
                f"SSIM: {val_metrics['val_ssim']:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s"
                f"{' 🏆' if is_best else ''}"
            )

        total_training_time = (datetime.now() - start_time).total_seconds()

        print(f"\n{'='*70}")
        print(f"TRAINING COMPLETED!")
        print(f"{'='*70}")
        print(f"📊 Best validation loss: {best_val_loss:.4f}")
        print(f"⏱️ Total training time: {total_training_time/3600:.2f} hours")
        print(f"📁 Checkpoints saved: {self.checkpoints_dir}")
        print(f"📝 Training log: {self.log_file}")
        print(f"{'='*70}")


def main():
    """Main function to run training"""
    parser = argparse.ArgumentParser(description="Train PET Denoising Model")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to configuration YAML file"
    )

    args = parser.parse_args()

    trainer = PETTrainer(args.config)
    trainer.train()


if __name__ == "__main__":
    main()
