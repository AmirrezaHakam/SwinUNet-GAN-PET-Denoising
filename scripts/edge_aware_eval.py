"""Post-hoc edge-aware evaluation for Phase 2 and Phase 3 PET denoising models.

Computes per-slice PSNR, SSIM, RMSE, MAE, Edge-Weighted MAE (EW-MAE), and
Gradient-Magnitude MAE (GM-MAE) using Sobel gradients.
"""

import argparse
import csv
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PETDataset
from src.metrics.image_quality import edge_weighted_mae, gradient_magnitude_mae
from src.models.swin_unet import SwinUNet

DEFAULT_TEST_CSV = PROJECT_ROOT / "data/processed/stage07_dataset_splits/test_split.csv"
DEFAULT_P2_CKPT = (
    PROJECT_ROOT / "experiments/exp001_baseline_swin_unet/checkpoints/best.pth"
)
DEFAULT_P3_CKPT = (
    PROJECT_ROOT / "experiments/exp002_gan_refinement/checkpoints/best_gan.pth"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "docs/edge_aware_results"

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
    dropout=0.0,
    attn_dropout=0.0,
)

LAMBDA_EDGE_DEFAULT = 2.0
METRIC_COLS = ["psnr", "ssim", "rmse", "mae", "ew_mae", "gm_mae"]


def _strip_module_prefix(sd: dict) -> OrderedDict:
    return OrderedDict(
        (k[7:] if k.startswith("module.") else k, v) for k, v in sd.items()
    )


def load_checkpoint(path: Path, device: torch.device) -> OrderedDict:
    """Load generator/model state dict from Phase 2 or Phase 3 checkpoints."""
    ckpt = torch.load(str(path), map_location=device)
    if "generator_state_dict" in ckpt:
        sd = ckpt["generator_state_dict"]
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    sd = _strip_module_prefix(sd)
    return OrderedDict(
        (k, v) for k, v in sd.items() if not k.startswith("perceptual_loss")
    )


def build_model(device: torch.device, checkpoint: Path) -> nn.Module:
    """Instantiate SwinUNet and load trained checkpoint weights."""
    model = SwinUNet(**MODEL_CFG)
    sd = load_checkpoint(checkpoint, device)
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError:
        model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def build_dataloader(test_csv: Path) -> DataLoader:
    """Build test DataLoader using PETDataset."""
    ds = PETDataset(
        csv_path=str(test_csv),
        mode="test",
        normalize_method="minmax",
        percentile_range=(1.0, 99.0),
        augment_config={"enabled": False},
    )
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)


def compute_all_metrics(
    pred: np.ndarray, target: np.ndarray, lambda_edge: float = 2.0
) -> Dict[str, float]:
    """Compute PSNR, SSIM, RMSE, MAE, EW-MAE, and GM-MAE for a 2D slice pair."""
    pred = np.clip(pred, 0.0, 1.0)
    target = np.clip(target, 0.0, 1.0)
    return {
        "psnr": float(skimage_psnr(target, pred, data_range=1.0)),
        "ssim": float(skimage_ssim(target, pred, data_range=1.0)),
        "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
        "mae": float(np.mean(np.abs(pred - target))),
        "ew_mae": edge_weighted_mae(pred, target, lambda_edge=lambda_edge),
        "gm_mae": gradient_magnitude_mae(pred, target),
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    lambda_edge: float,
    desc: str = "Evaluating",
) -> List[dict]:
    """Run inference over test set and collect per-slice metrics."""
    rows = []
    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(loader, desc=desc, unit="slice")):
            inp = batch["input"].to(device)  # (1, 1, H, W)
            target = batch["target"].to(device)  # (1, 1, H, W)
            subj = batch["subject_id"][0]

            pred = model(inp)
            pred_np = pred.squeeze().cpu().numpy().astype(np.float32)
            target_np = target.squeeze().cpu().numpy().astype(np.float32)

            metrics = compute_all_metrics(pred_np, target_np, lambda_edge=lambda_edge)
            rows.append({"slice_idx": idx, "subject_id": subj, **metrics})
    return rows


def save_per_slice_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["slice_idx", "subject_id"] + METRIC_COLS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_summary(rows: List[dict]) -> dict:
    df = pd.DataFrame(rows)[METRIC_COLS]
    return {col: (float(df[col].mean()), float(df[col].std())) for col in METRIC_COLS}


def save_summary_csv(summaries: Dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"model": model_name, "metric": metric, "mean": mean, "std": std}
        for model_name, summary in summaries.items()
        for metric, (mean, std) in summary.items()
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "metric", "mean", "std"])
        writer.writeheader()
        writer.writerows(rows)


def save_summary_txt(
    summaries: Dict[str, dict],
    path: Path,
    lambda_edge: float,
    n_slices: Dict[str, int],
    p2_ckpt: Path,
    p3_ckpt: Path,
) -> None:
    lines = [
        "=" * 70,
        "EDGE-AWARE EVALUATION — POST-HOC RESULTS",
        "=" * 70,
        "",
        f"Edge-Weighted MAE lambda : {lambda_edge}",
        f"  formula : EW-MAE = mean( |pred - target| * (1 + {lambda_edge} * G_norm) )",
        "  G_norm  : Sobel(target) / max(Sobel(target))",
        "",
        "Gradient-Magnitude MAE",
        "  formula : GM-MAE = mean( |Sobel(pred) - Sobel(target)| )",
        "",
    ]

    col_w = 12
    lines.append(
        f"{'Metric':<10}" + "".join(f"{name:>{col_w * 2 + 3}}" for name in summaries)
    )
    lines.append("-" * 70)
    lines.append(
        f"{'':10}" + "".join(f"{'mean':>{col_w}} {'std':>{col_w}}  " for _ in summaries)
    )
    lines.append("-" * 70)

    for metric in METRIC_COLS:
        row = f"{metric.upper():<10}"
        for s in summaries.values():
            mean, std = s[metric]
            row += f"{mean:>{col_w}.4f} {std:>{col_w}.4f}  "
        lines.append(row)

    lines.append("-" * 70)
    for name, n in n_slices.items():
        lines.append(f"  {name}: N = {n} slices")
    lines.append("")
    lines.append(f"Checkpoints: Phase 2={p2_ckpt} | Phase 3={p3_ckpt}")
    lines.append("=" * 70)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc edge-aware evaluation for PET denoising (Phase 2 & 3)"
    )
    parser.add_argument("--lambda_edge", type=float, default=LAMBDA_EDGE_DEFAULT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test_csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--p2_checkpoint", type=Path, default=DEFAULT_P2_CKPT)
    parser.add_argument("--p3_checkpoint", type=Path, default=DEFAULT_P3_CKPT)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--phase", type=str, default="both", choices=["2", "3", "both"]
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    if not args.test_csv.exists():
        sys.exit(f"[ERROR] Test CSV not found: {args.test_csv}")

    summaries: Dict[str, dict] = {}
    n_slices: Dict[str, int] = {}

    if args.phase in ("2", "both") and args.p2_checkpoint.exists():
        t0 = time.time()
        loader = build_dataloader(args.test_csv)
        model = build_model(device, args.p2_checkpoint)
        rows = evaluate_model(
            model, loader, device, lambda_edge=args.lambda_edge, desc="Phase 2 inference"
        )
        print(f"Phase 2 completed in {time.time() - t0:.1f}s")
        save_per_slice_csv(rows, args.output_dir / "phase2_edge_metrics.csv")
        summaries["Phase2"] = compute_summary(rows)
        n_slices["Phase2"] = len(rows)

    if args.phase in ("3", "both") and args.p3_checkpoint.exists():
        t0 = time.time()
        loader = build_dataloader(args.test_csv)
        model = build_model(device, args.p3_checkpoint)
        rows = evaluate_model(
            model, loader, device, lambda_edge=args.lambda_edge, desc="Phase 3 inference"
        )
        print(f"Phase 3 completed in {time.time() - t0:.1f}s")
        save_per_slice_csv(rows, args.output_dir / "phase3_edge_metrics.csv")
        summaries["Phase3"] = compute_summary(rows)
        n_slices["Phase3"] = len(rows)

    if summaries:
        save_summary_csv(summaries, args.output_dir / "edge_metrics_summary.csv")
        save_summary_txt(
            summaries,
            args.output_dir / "edge_metrics_summary.txt",
            lambda_edge=args.lambda_edge,
            n_slices=n_slices,
            p2_ckpt=args.p2_checkpoint,
            p3_ckpt=args.p3_checkpoint,
        )


if __name__ == "__main__":
    main()
