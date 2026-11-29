"""Single-volume / NIfTI inference entry point for SwinPix PET denoising."""

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.swin_unet import SwinUNet


def load_generator(
    checkpoint_path: Path, model_cfg: dict, device: torch.device
) -> SwinUNet:
    """Instantiate SwinUNet and load Phase 2 or Phase 3 generator weights."""
    model = SwinUNet(
        img_size=model_cfg.get("img_size", 256),
        patch_size=model_cfg.get("patch_size", 4),
        in_channels=model_cfg.get("in_channels", 1),
        num_classes=model_cfg.get("num_classes", 1),
        embed_dim=model_cfg.get("embed_dim", 96),
        depths=model_cfg.get("depths", [2, 2, 6, 2]),
        decoder_depths=model_cfg.get("decoder_depths", [2, 2, 2]),
        num_heads=model_cfg.get("num_heads", [3, 6, 12, 24]),
        window_size=model_cfg.get("window_size", 8),
        mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
        qkv_bias=model_cfg.get("qkv_bias", True),
        dropout=0.0,
        attn_dropout=0.0,
    )
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    if "generator_state_dict" in ckpt:
        state_dict = ckpt["generator_state_dict"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    cleaned = OrderedDict(
        (k[7:] if k.startswith("module.") else k, v)
        for k, v in state_dict.items()
        if not k.startswith("perceptual_loss")
    )
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval()


def preprocess_slice(slice_2d: np.ndarray, image_size: int = 256) -> torch.Tensor:
    """Clip to [1st, 99th] percentiles, min-max normalize to [0, 1], and resize."""
    vmin, vmax = np.percentile(slice_2d, (1.0, 99.0))
    clipped = np.clip(slice_2d.astype(np.float32), vmin, vmax)
    norm = (clipped - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(clipped)

    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    resized = TF.resize(
        tensor,
        size=[image_size, image_size],
        interpolation=TF.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return resized


@torch.no_grad()
def main() -> None:
    """Run PET denoising inference on a 2D/3D NIfTI file and save output."""
    parser = argparse.ArgumentParser(description="SwinPix PET Denoising Inference")
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to noisy .nii/.nii.gz file"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to save denoised .npy or .png"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "experiments/exp002_gan_refinement/checkpoints/best_gan.pth",
        help="Path to Phase 2 or Phase 3 checkpoint (.pth)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/phase3_gan.yaml",
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--slice-idx",
        type=int,
        default=None,
        help="Axial slice index for 3D volumes (default: center slice)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda", choices=["cuda", "cpu"]
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"].get("generator", cfg["model"])

    device = torch.device(
        args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    model = load_generator(args.checkpoint, model_cfg, device)

    data = nib.load(str(args.input)).get_fdata()
    if data.ndim == 3:
        z = args.slice_idx if args.slice_idx is not None else data.shape[2] // 2
        slice_2d = data[:, :, z]
    elif data.ndim == 2:
        slice_2d = data
    else:
        raise ValueError(f"Expected 2D or 3D NIfTI volume, got shape {data.shape}")

    x = preprocess_slice(slice_2d, image_size=model_cfg.get("img_size", 256)).to(device)
    pred = np.clip(model(x).squeeze().cpu().numpy(), 0.0, 1.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".npy":
        np.save(args.output, pred)
    else:
        import matplotlib.pyplot as plt

        plt.imsave(str(args.output), pred, cmap="gray", vmin=0.0, vmax=1.0)
    print(f"Saved denoised prediction to {args.output}")


if __name__ == "__main__":
    main()
