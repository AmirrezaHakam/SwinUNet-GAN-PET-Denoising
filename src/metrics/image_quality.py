"""Evaluation metrics for PET image quality and edge-preservation assessment."""

from typing import Dict, Optional

import numpy as np
import torch
from scipy.ndimage import sobel
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calc_psnr(
    output: torch.Tensor, target: torch.Tensor, data_range: Optional[float] = None
) -> float:
    """Calculate average Peak Signal-to-Noise Ratio across a batch.

    Args:
        output: Model prediction tensor of shape ``(B, 1, H, W)``.
        target: Ground-truth tensor of shape ``(B, 1, H, W)``.
        data_range: Maximum possible pixel range (auto-detected per slice if None).

    Returns:
        Mean PSNR (dB) across the batch.
    """
    output_np = output.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    psnr_values = []
    for i in range(output_np.shape[0]):
        pred = output_np[i, 0, :, :]
        gt = target_np[i, 0, :, :]
        dr = (gt.max() - gt.min()) if data_range is None else data_range
        psnr_values.append(peak_signal_noise_ratio(gt, pred, data_range=dr))

    return float(np.mean(psnr_values))


def calc_ssim(
    output: torch.Tensor, target: torch.Tensor, data_range: Optional[float] = None
) -> float:
    """Calculate average Structural Similarity Index across a batch.

    Args:
        output: Model prediction tensor of shape ``(B, 1, H, W)``.
        target: Ground-truth tensor of shape ``(B, 1, H, W)``.
        data_range: Maximum possible pixel range (auto-detected per slice if None).

    Returns:
        Mean SSIM across the batch.
    """
    output_np = output.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    ssim_values = []
    for i in range(output_np.shape[0]):
        pred = output_np[i, 0, :, :]
        gt = target_np[i, 0, :, :]
        dr = (gt.max() - gt.min()) if data_range is None else data_range
        ssim_values.append(structural_similarity(gt, pred, data_range=dr))

    return float(np.mean(ssim_values))


def calculate_metrics(output: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Calculate batch PSNR and SSIM metrics."""
    return {"psnr": calc_psnr(output, target), "ssim": calc_ssim(output, target)}


def sobel_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude ``sqrt(Gx^2 + Gy^2)`` of a 2D array."""
    gx = sobel(img, axis=0)
    gy = sobel(img, axis=1)
    return np.sqrt(gx**2 + gy**2)


def edge_weighted_mae(
    pred: np.ndarray, target: np.ndarray, lambda_edge: float = 2.0
) -> float:
    """Compute Edge-Weighted MAE: ``mean(|pred - target| * (1 + lambda * G_norm))``.

    Args:
        pred: Predicted 2D slice in ``[0, 1]``.
        target: Reference 2D slice in ``[0, 1]``.
        lambda_edge: Weight placed on normalized edge pixels (default: 2.0).

    Returns:
        Scalar EW-MAE value.
    """
    g = sobel_magnitude(target)
    g_max = g.max()
    g_norm = g / g_max if g_max > 1e-8 else g
    weights = 1.0 + lambda_edge * g_norm
    return float(np.mean(np.abs(pred - target) * weights))


def gradient_magnitude_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Gradient-Magnitude MAE: ``mean(|Sobel(pred) - Sobel(target)|)``."""
    g_pred = sobel_magnitude(pred)
    g_target = sobel_magnitude(target)
    return float(np.mean(np.abs(g_pred - g_target)))
