"""GAN training engine for Phase 3 PET denoising refinement."""

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.dataset import PETDataset
from src.losses.perceptual_loss import VGGPerceptualLoss
from src.models.discriminator import PatchGANDiscriminator
from src.models.swin_unet import SwinUNet


class GANTrainer:
    """
    Complete GAN training pipeline for PET denoising refinement
    Loads pre-trained Swin-UNet (Phase 2) and fine-tunes with adversarial loss
    """

    def __init__(self, config_path: str):
        """
        Initialize GAN trainer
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

        print(f"🚀 Initializing GAN Experiment: {self.exp_name}")
        print(f"📁 Output Directory: {self.output_dir}")
        print(f"🔧 Device: {self.device}")

    def _load_config(self) -> dict:
        """Load YAML configuration"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            config = yaml.safe_load(f)

        return config

    def _setup_device(self) -> torch.device:
        """Setup computing device"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"🎮 CUDA: {torch.cuda.get_device_name()}")
        else:
            device = torch.device("cpu")
            print("💻 Using CPU")

        return device

    def _set_seeds(self):
        """Set random seeds"""
        seed = self.config["experiment"].get("seed", 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"🎲 Seed: {seed}")

    def _create_directories(self):
        """Create output directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)

    def _setup_logging(self):
        """Initialize CSV logging"""
        self.log_file = self.logs_dir / "gan_training_log.csv"

        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "g_loss",
                    "g_adv_loss",
                    "g_pixel_loss",
                    "g_perceptual_loss",
                    "d_loss",
                    "d_real_loss",
                    "d_fake_loss",
                    "val_psnr",
                    "val_ssim",
                    "lr_g",
                    "lr_d",
                    "time_elapsed",
                ]
            )

    def _setup_data(self) -> Tuple[DataLoader, DataLoader]:
        """Setup data loaders"""
        print("\n📊 Setting up data loaders...")

        data_config = self.config["data"]

        train_dataset = PETDataset(
            csv_path=data_config["train_csv"],
            mode="train",
            normalize_method="minmax",
            percentile_range=(1.0, 99.0),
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
        )

        print(f"   ✓ Train samples: {len(train_dataset)}")
        print(f"   ✓ Val samples: {len(val_dataset)}")

        return train_loader, val_loader

    def _setup_generator(self) -> nn.Module:
        """Setup generator (Swin-UNet) and load Phase 2 weights"""
        print("\n🏗️ Setting up Generator (Swin-UNet)...")

        model_config = self.config["model"]["generator"]

        generator = SwinUNet(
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
            dropout=model_config.get("dropout", 0.0),
            attn_dropout=model_config.get("attn_dropout", 0.0),
        )

        phase2_weights = self.config["training"]["phase2_checkpoint"]

        if not Path(phase2_weights).exists():
            raise FileNotFoundError(
                f"❌ Phase 2 checkpoint not found: {phase2_weights}"
            )

        print(f"   🔄 Loading Phase 2 weights: {phase2_weights}")

        checkpoint = torch.load(phase2_weights, map_location=self.device)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        try:
            generator.load_state_dict(state_dict, strict=True)
            print("   ✅ Phase 2 weights loaded successfully (Strict match)!")
        except Exception as e:
            print(f"   ⚠️ Strict load failed, trying loose load: {e}")
            generator.load_state_dict(state_dict, strict=False)
            print("   ✅ Phase 2 weights loaded (Loose match)!")

        generator = generator.to(self.device)

        total_params = sum(p.numel() for p in generator.parameters())
        trainable_params = sum(
            p.numel() for p in generator.parameters() if p.requires_grad
        )
        print(
            f"   ✓ Generator parameters: {total_params:,} (Trainable: {trainable_params:,})"
        )

        return generator

    def _setup_discriminator(self) -> nn.Module:
        """Setup discriminator"""
        print("\n🏗️ Setting up Discriminator (PatchGAN)...")

        disc_config = self.config["model"]["discriminator"]

        discriminator = PatchGANDiscriminator(
            in_channels=disc_config["in_channels"],
            base_channels=disc_config["base_channels"],
            num_layers=disc_config["n_layers"],
            use_spectral_norm=disc_config["norm_type"] == "spectral",
        )

        discriminator = discriminator.to(self.device)

        total_params = sum(p.numel() for p in discriminator.parameters())
        print(f"   ✓ Discriminator parameters: {total_params:,}")

        return discriminator

    def _setup_optimizers(
        self, generator: nn.Module, discriminator: nn.Module
    ) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        """Setup optimizers for G and D"""
        print("\n⚙️ Setting up optimizers...")

        optimG_config = self.config["training"]["g_optimizer"]
        optimD_config = self.config["training"]["d_optimizer"]

        optimizer_G = Adam(
            generator.parameters(),
            lr=optimG_config["lr_G"],
            betas=tuple(optimG_config.get("betas", (0.5, 0.999))),
        )

        optimizer_D = Adam(
            discriminator.parameters(),
            lr=optimD_config["lr_D"],
            betas=tuple(optimD_config.get("betas", (0.5, 0.999))),
        )

        print(f"   ✓ Optimizer G: Adam (lr={optimG_config['lr_G']})")
        print(f"   ✓ Optimizer D: Adam (lr={optimD_config['lr_D']})")

        return optimizer_G, optimizer_D

    def _setup_losses(self) -> Tuple[nn.Module, nn.Module]:
        """Setup loss functions"""
        print("\n📉 Setting up loss functions...")

        perceptual_loss = VGGPerceptualLoss(
            feature_layers=["relu3_3", "relu4_3", "relu5_3"], normalize_input=True
        ).to(self.device)

        adversarial_loss = nn.MSELoss()

        print("   ✓ Perceptual: VGG19 (3 layers)")
        print("   ✓ Adversarial: MSE (LSGAN)")

        return perceptual_loss, adversarial_loss

    def calculate_psnr(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calculate PSNR"""
        mse = torch.mean((pred - target) ** 2)
        if mse == 0:
            return float("inf")

        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
        return psnr.item()

    def calculate_ssim(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calculate SSIM"""

        def ssim_single(img1, img2):
            C1, C2 = 0.01**2, 0.03**2
            mu1, mu2 = torch.mean(img1), torch.mean(img2)
            sigma1_sq = torch.mean(img1**2) - mu1**2
            sigma2_sq = torch.mean(img2**2) - mu2**2
            sigma12 = torch.mean(img1 * img2) - mu1 * mu2

            num = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
            den = (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
            return num / den

        ssim_vals = [ssim_single(pred[i], target[i]) for i in range(pred.size(0))]
        return torch.stack(ssim_vals).mean().item()

    def train_epoch(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        train_loader: DataLoader,
        optimizer_G: torch.optim.Optimizer,
        optimizer_D: torch.optim.Optimizer,
        perceptual_loss: nn.Module,
        adversarial_loss: nn.Module,
        epoch: int,
    ) -> Dict[str, float]:
        """Train for one epoch with Conditional GAN logic"""
        generator.train()
        discriminator.train()

        loss_config = self.config["training"]["loss_weights"]
        lambda_pixel = loss_config["pixel_weight"]
        lambda_perceptual = loss_config["perceptual_weight"]
        lambda_adv = loss_config["adv_weight"]

        total_g_loss = 0.0
        total_g_adv = 0.0
        total_g_pixel = 0.0
        total_g_perceptual = 0.0
        total_d_loss = 0.0
        total_d_real = 0.0
        total_d_fake = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)

        for batch in pbar:
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)
            batch_size = inputs.size(0)

            with torch.no_grad():
                dummy_pair = torch.cat([inputs[:1], targets[:1]], dim=1)
                dummy_pred = discriminator(dummy_pair)
                spatial_h, spatial_w = dummy_pred.shape[2], dummy_pred.shape[3]

            real_labels = torch.ones(batch_size, 1, spatial_h, spatial_w).to(
                self.device
            )
            fake_labels = torch.zeros(batch_size, 1, spatial_h, spatial_w).to(
                self.device
            )

            optimizer_D.zero_grad()

            with torch.no_grad():
                fake_images = generator(inputs)

            real_pair = torch.cat([inputs, targets], dim=1)
            fake_pair_d = torch.cat([inputs, fake_images.detach()], dim=1)

            pred_real = discriminator(real_pair)
            pred_fake = discriminator(fake_pair_d)

            loss_real = adversarial_loss(pred_real, real_labels)
            loss_fake = adversarial_loss(pred_fake, fake_labels)

            loss_D = (loss_real + loss_fake) * 0.5
            loss_D.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()

            fake_images = generator(inputs)
            fake_pair_g = torch.cat([inputs, fake_images], dim=1)

            pred_fake = discriminator(fake_pair_g)
            loss_G_adv = adversarial_loss(pred_fake, real_labels)

            loss_G_pixel = torch.mean(torch.abs(fake_images - targets))
            loss_G_perceptual = perceptual_loss(fake_images, targets)

            loss_G = (
                lambda_adv * loss_G_adv
                + lambda_pixel * loss_G_pixel
                + lambda_perceptual * loss_G_perceptual
            )

            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            optimizer_G.step()

            total_g_loss += loss_G.item()
            total_g_adv += loss_G_adv.item()
            total_g_pixel += loss_G_pixel.item()
            total_g_perceptual += loss_G_perceptual.item()
            total_d_loss += loss_D.item()
            total_d_real += loss_real.item()
            total_d_fake += loss_fake.item()
            num_batches += 1

            pbar.set_postfix({"G": f"{loss_G.item():.4f}", "D": f"{loss_D.item():.4f}"})

        metrics = {
            "g_loss": total_g_loss / num_batches,
            "g_adv_loss": total_g_adv / num_batches,
            "g_pixel_loss": total_g_pixel / num_batches,
            "g_perceptual_loss": total_g_perceptual / num_batches,
            "d_loss": total_d_loss / num_batches,
            "d_real_loss": total_d_real / num_batches,
            "d_fake_loss": total_d_fake / num_batches,
        }

        return metrics

    def validate_epoch(
        self, generator: nn.Module, val_loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        """Validate for one epoch"""
        generator.eval()

        total_psnr = 0.0
        total_ssim = 0.0
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)

            for batch in pbar:
                inputs = batch["input"].to(self.device)
                targets = batch["target"].to(self.device)

                outputs = generator(inputs)

                psnr = self.calculate_psnr(outputs, targets)
                ssim = self.calculate_ssim(outputs, targets)

                total_psnr += psnr
                total_ssim += ssim
                num_batches += 1

                pbar.set_postfix({"PSNR": f"{psnr:.2f}", "SSIM": f"{ssim:.4f}"})

        metrics = {
            "val_psnr": total_psnr / num_batches,
            "val_ssim": total_ssim / num_batches,
        }

        return metrics

    def save_checkpoint(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        optimizer_G: torch.optim.Optimizer,
        optimizer_D: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ):
        """Save checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_G_state_dict": optimizer_G.state_dict(),
            "optimizer_D_state_dict": optimizer_D.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        latest_path = self.checkpoints_dir / "latest_gan.pth"
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = self.checkpoints_dir / "best_gan.pth"
            torch.save(checkpoint, best_path)
            print(f"   🏆 Best model saved (PSNR={metrics['val_psnr']:.2f})")

    def log_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr_g: float,
        lr_d: float,
        elapsed_time: float,
    ):
        """Log metrics to CSV"""
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch + 1,
                    train_metrics["g_loss"],
                    train_metrics["g_adv_loss"],
                    train_metrics["g_pixel_loss"],
                    train_metrics["g_perceptual_loss"],
                    train_metrics["d_loss"],
                    train_metrics["d_real_loss"],
                    train_metrics["d_fake_loss"],
                    val_metrics["val_psnr"],
                    val_metrics["val_ssim"],
                    lr_g,
                    lr_d,
                    elapsed_time,
                ]
            )

    def train(self):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"STARTING GAN TRAINING: {self.exp_name}")
        print(f"{'='*70}")

        start_time = datetime.now()

        train_loader, val_loader = self._setup_data()
        generator = self._setup_generator()
        discriminator = self._setup_discriminator()
        optimizer_G, optimizer_D = self._setup_optimizers(generator, discriminator)
        perceptual_loss, adversarial_loss = self._setup_losses()

        num_epochs = self.config["training"]["epochs"]
        best_psnr = 0.0

        print(f"\n🚀 Starting GAN training for {num_epochs} epochs...")
        print(f"{'='*70}")

        for epoch in range(num_epochs):
            epoch_start = datetime.now()

            train_metrics = self.train_epoch(
                generator,
                discriminator,
                train_loader,
                optimizer_G,
                optimizer_D,
                perceptual_loss,
                adversarial_loss,
                epoch,
            )

            val_metrics = self.validate_epoch(generator, val_loader, epoch)

            lr_g = optimizer_G.param_groups[0]["lr"]
            lr_d = optimizer_D.param_groups[0]["lr"]

            epoch_time = (datetime.now() - epoch_start).total_seconds()

            is_best = val_metrics["val_psnr"] > best_psnr
            if is_best:
                best_psnr = val_metrics["val_psnr"]

            all_metrics = {**train_metrics, **val_metrics}
            self.save_checkpoint(
                generator,
                discriminator,
                optimizer_G,
                optimizer_D,
                epoch,
                all_metrics,
                is_best,
            )

            self.log_metrics(epoch, train_metrics, val_metrics, lr_g, lr_d, epoch_time)

            print(
                f"Epoch {epoch+1:3d}/{num_epochs} | "
                f"G: {train_metrics['g_loss']:.4f} | "
                f"D: {train_metrics['d_loss']:.4f} | "
                f"PSNR: {val_metrics['val_psnr']:.2f} | "
                f"SSIM: {val_metrics['val_ssim']:.4f} | "
                f"Time: {epoch_time:.1f}s"
                f"{' 🏆' if is_best else ''}"
            )

        total_time = (datetime.now() - start_time).total_seconds()

        print(f"\n{'='*70}")
        print(f"GAN TRAINING COMPLETED!")
        print(f"{'='*70}")
        print(f"📊 Best PSNR: {best_psnr:.2f} dB")
        print(f"⏱️ Total time: {total_time/3600:.2f} hours")
        print(f"{'='*70}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train GAN for PET Denoising")
    parser.add_argument("--config", type=str, required=True, help="Config YAML")

    args = parser.parse_args()

    trainer = GANTrainer(args.config)
    trainer.train()
