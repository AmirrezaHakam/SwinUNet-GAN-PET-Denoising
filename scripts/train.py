"""Entry point for Phase 2 supervised Swin-UNet PET denoising training."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import PETTrainer


def main() -> None:
    """Parse CLI arguments and launch Phase 2 Swin-UNet training."""
    parser = argparse.ArgumentParser(
        description="Train Hybrid Swin-UNet for PET Denoising (Phase 2)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs/phase2_swin_unet.yaml"),
        help="Path to Phase 2 training configuration YAML file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    trainer = PETTrainer(config_path=str(config_path))
    trainer.train()


if __name__ == "__main__":
    main()
