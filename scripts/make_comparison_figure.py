"""Generate 4-column qualitative comparison figures from trained checkpoints."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PETDataset
from src.models.swin_unet import SwinUNet

DEFAULT_TEST_CSV = PROJECT_ROOT / "data/processed/stage07_dataset_splits/test_split.csv"
DEFAULT_P2_CKPT = (
    PROJECT_ROOT / "experiments/exp001_baseline_swin_unet/checkpoints/best.pth"
)
DEFAULT_P3_CKPT = (
    PROJECT_ROOT / "experiments/exp002_gan_refinement/checkpoints/best_gan.pth"
)
DEFAULT_OUT_PATH = PROJECT_ROOT / "assets/qualitative_comparison.png"

SLICES = [2, 34, 38]

MODEL_CFG = dict(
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
    dropout=0.0,
    attn_dropout=0.0,
)


def load_model(ckpt_path: Path, device: torch.device) -> SwinUNet:
    """Load Phase 2 or Phase 3 SwinUNet weights."""
    model = SwinUNet(**MODEL_CFG)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    sd = ckpt.get("generator_state_dict") or ckpt.get("model_state_dict") or ckpt
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def infer(model: SwinUNet, x: torch.Tensor, device: torch.device) -> np.ndarray:
    """Run single-slice forward inference and return 2D numpy array."""
    return model(x.unsqueeze(0).to(device)).squeeze().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 4-column qualitative PET reconstruction comparison"
    )
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--p2-checkpoint", type=Path, default=DEFAULT_P2_CKPT)
    parser.add_argument("--p3-checkpoint", type=Path, default=DEFAULT_P3_CKPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PETDataset(
        csv_path=str(args.test_csv),
        mode="test",
        normalize_method="minmax",
        percentile_range=(1.0, 99.0),
        augment_config={"enabled": False},
    )
    p2 = load_model(args.p2_checkpoint, device)
    p3 = load_model(args.p3_checkpoint, device)

    fig, axes = plt.subplots(len(SLICES), 4, figsize=(14, 11.6), facecolor="white")
    fig.suptitle(
        "Qualitative Reconstruction Comparison (Brain PET)",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    for r, idx in enumerate(SLICES):
        item = ds[idx]
        noisy = item["input"].squeeze().numpy()
        gt = item["target"].squeeze().numpy()
        o2 = np.clip(infer(p2, item["input"], device), 0, 1)
        o3 = np.clip(infer(p3, item["input"], device), 0, 1)

        panels = [
            (noisy, f"Noisy Input (Slice {idx})"),
            (o2, f"Phase 2 (Swin-UNet)\nPSNR = {psnr(gt, o2, data_range=1.0):.2f} dB"),
            (o3, f"Phase 3 (GAN-Refined)\nPSNR = {psnr(gt, o3, data_range=1.0):.2f} dB"),
            (gt, "Ground Truth"),
        ]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_title(title, fontsize=11, color="black", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.subplots_adjust(
        left=0.01, right=0.99, bottom=0.01, top=0.925, wspace=0.06, hspace=0.22
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved comparison figure to {args.output}")


if __name__ == "__main__":
    main()
