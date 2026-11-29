"""Entry point for Phase 3 conditional PatchGAN refinement training."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.gan_trainer import GANTrainer


def main() -> None:
    """Parse CLI arguments and launch Phase 3 PatchGAN refinement training."""
    parser = argparse.ArgumentParser(
        description="Train Conditional PatchGAN for PET Denoising (Phase 3)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs/phase3_gan.yaml"),
        help="Path to GAN configuration YAML file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    trainer = GANTrainer(config_path=str(config_path))
    trainer.train()


if __name__ == "__main__":
    main()
