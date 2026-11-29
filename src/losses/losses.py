"""
Hybrid Loss Function for PET Denoising
Combines L1/Charbonnier, SSIM, and Frequency Domain losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridLoss(nn.Module):
    """
    Hybrid loss combining:
    - Base Loss (L1 or Charbonnier - pixel-wise reconstruction)
    - SSIM Loss (structural similarity)
    - Frequency Domain Loss (spectral consistency)

    Args:
        base_loss: Base loss function (nn.L1Loss or CharbonnierLoss)
        l1_weight: Weight for base loss component
        ssim_weight: Weight for SSIM loss component
        freq_weight: Weight for frequency domain loss component
    """

    def __init__(
        self,
        base_loss: nn.Module = None,
        l1_weight: float = 1.0,
        ssim_weight: float = 1.0,
        freq_weight: float = 0.1,
    ):
        super().__init__()

        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.freq_weight = freq_weight

        self.base_loss = base_loss if base_loss is not None else nn.L1Loss()

    def ssim_loss(
        self, pred: torch.Tensor, target: torch.Tensor, window_size: int = 11
    ) -> torch.Tensor:
        """
        Calculate SSIM loss

        Args:
            pred: Predicted images (B, C, H, W)
            target: Target images (B, C, H, W)
            window_size: Size of Gaussian window

        Returns:
            SSIM loss value (1 - SSIM to make it a loss)
        """
        C1 = 0.01**2
        C2 = 0.03**2

        mu_pred = F.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
        mu_target = F.avg_pool2d(
            target, window_size, stride=1, padding=window_size // 2
        )

        mu_pred_sq = mu_pred**2
        mu_target_sq = mu_target**2
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = (
            F.avg_pool2d(pred**2, window_size, stride=1, padding=window_size // 2)
            - mu_pred_sq
        )
        sigma_target_sq = (
            F.avg_pool2d(target**2, window_size, stride=1, padding=window_size // 2)
            - mu_target_sq
        )
        sigma_pred_target = (
            F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2)
            - mu_pred_target
        )

        numerator = (2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)
        denominator = (mu_pred_sq + mu_target_sq + C1) * (
            sigma_pred_sq + sigma_target_sq + C2
        )

        ssim_map = numerator / (denominator + 1e-8)
        ssim_value = ssim_map.mean()

        return 1.0 - ssim_value

    def frequency_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate frequency domain loss using 2D FFT

        Args:
            pred: Predicted images (B, C, H, W)
            target: Target images (B, C, H, W)

        Returns:
            Frequency domain loss
        """
        pred_fft = torch.fft.fft2(pred)
        target_fft = torch.fft.fft2(target)

        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        freq_loss = F.l1_loss(pred_mag, target_mag)

        return freq_loss

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Calculate total hybrid loss

        Args:
            pred: Predicted images (B, C, H, W)
            target: Target images (B, C, H, W)

        Returns:
            Dictionary containing:
                - total_loss: Weighted sum of all losses
                - l1_loss: Base loss component (L1 or Charbonnier)
                - ssim_loss: SSIM component
                - freq_loss: Frequency domain component
        """
        base = self.base_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        freq = self.frequency_loss(pred, target)

        total = (
            self.l1_weight * base + self.ssim_weight * ssim + self.freq_weight * freq
        )

        return {
            "total_loss": total,
            "l1_loss": base,
            "ssim_loss": ssim,
            "freq_loss": freq,
        }


class SSIMLoss(nn.Module):
    """
    Standalone SSIM Loss

    Args:
        window_size: Size of Gaussian window for SSIM calculation
    """

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate SSIM loss"""
        C1 = 0.01**2
        C2 = 0.03**2

        mu_pred = F.avg_pool2d(
            pred, self.window_size, stride=1, padding=self.window_size // 2
        )
        mu_target = F.avg_pool2d(
            target, self.window_size, stride=1, padding=self.window_size // 2
        )

        mu_pred_sq = mu_pred**2
        mu_target_sq = mu_target**2
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = (
            F.avg_pool2d(
                pred**2, self.window_size, stride=1, padding=self.window_size // 2
            )
            - mu_pred_sq
        )
        sigma_target_sq = (
            F.avg_pool2d(
                target**2, self.window_size, stride=1, padding=self.window_size // 2
            )
            - mu_target_sq
        )
        sigma_pred_target = (
            F.avg_pool2d(
                pred * target, self.window_size, stride=1, padding=self.window_size // 2
            )
            - mu_pred_target
        )

        numerator = (2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)
        denominator = (mu_pred_sq + mu_target_sq + C1) * (
            sigma_pred_sq + sigma_target_sq + C2
        )

        ssim_map = numerator / (denominator + 1e-8)

        return 1.0 - ssim_map.mean()


def get_loss_function(loss_type: str, **kwargs) -> nn.Module:
    """
    Factory function to get loss function by name

    Args:
        loss_type: Type of loss ('hybrid', 'l1', 'mse', 'ssim')
        **kwargs: Additional arguments for loss function

    Returns:
        Loss function module
    """
    loss_map = {
        "hybrid": HybridLoss,
        "l1": nn.L1Loss,
        "mse": nn.MSELoss,
        "ssim": SSIMLoss,
    }

    if loss_type not in loss_map:
        raise ValueError(
            f"Unknown loss type: {loss_type}. " f"Available: {list(loss_map.keys())}"
        )

    return loss_map[loss_type](**kwargs)
