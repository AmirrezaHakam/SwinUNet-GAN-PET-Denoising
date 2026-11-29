"""
Charbonnier Loss Implementation
A differentiable variant of L1 loss with smoother gradients
"""

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    """
    Charbonnier Loss (Pseudo-Huber Loss)

    L_char = sqrt(x^2 + epsilon^2)

    Provides smoother gradients than L1 near zero, improving convergence
    for image restoration tasks while maintaining robustness to outliers.

    Args:
        epsilon: Small constant for numerical stability (default: 1e-3)
        reduction: Specifies the reduction to apply ('mean', 'sum', 'none')
    """

    def __init__(self, epsilon: float = 1e-3, reduction: str = "mean"):
        super(CharbonnierLoss, self).__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate Charbonnier loss

        Args:
            pred: Predicted tensor (B, C, H, W)
            target: Target tensor (B, C, H, W)

        Returns:
            Charbonnier loss value
        """
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.epsilon * self.epsilon)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "none":
            return loss
        else:
            raise ValueError(f"Invalid reduction mode: {self.reduction}")
